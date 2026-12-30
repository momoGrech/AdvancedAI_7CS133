# Shared HAM10000 preprocessing and image loading for the coursework notebooks.

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight
from torchvision.transforms import v2


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Labels, class weights and CNN outputs must use the same order in every fold.
classes = np.array(["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"])
class_to_idx = {label: i for i, label in enumerate(classes)}


# This function gives rarer diagnoses more weight in the training loss. Count only the current
# fold's training images so validation frequencies cannot influence the model.
def calculate_class_weights(split_metadata, fold):
    labels = split_metadata.loc[split_metadata[fold] == "train", "dx"]
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return torch.tensor(weights, dtype=torch.float32, device=device)


# Learn the median age and category encodings from the training rows only.
# Keep image IDs as the index so each feature row can be joined to its embedding.
def preprocess_metadata(split_metadata, fold):
    by_image = split_metadata.set_index("image_id")
    features = ["age", "sex", "localization"]
    train = by_image.loc[by_image[fold] == "train", features]
    validation = by_image.loc[by_image[fold] == "validation", features]

    preprocessor = ColumnTransformer([
        ("age", SimpleImputer(strategy="median"), ["age"]),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         ["sex", "localization"]),
    ], verbose_feature_names_out=False).set_output(transform="pandas")

    X_train = preprocessor.fit_transform(train)
    X_validation = preprocessor.transform(validation)
    return X_train, X_validation


# Convert each JPEG to three RGB channels and close the file after reading it.
def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


resize = v2.Resize((168, 224), antialias=True)
padding_colour = (124, 116, 104)
pad = v2.Pad((0, 28), fill=padding_colour)
eval_transform = v2.Compose([resize, pad, v2.ToImage()])

normalise = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


# Accept either individual examples from the preparation notebook or a batch.
# Scale pixel values to [0, 1] before applying the ImageNet channel statistics.
def prepare_batch(images):
    if not torch.is_tensor(images):
        images = torch.stack(images)
    return normalise(images.to(device, non_blocking=True).float() / 255)


# Select rows in metadata order so the same fold masks work on images and labels.
# Cache only the resized pixels as uint8, leaving random transforms for each epoch.
def cache_images(split_metadata, image_paths, fold, partition):
    rows = split_metadata.loc[split_metadata[fold] == partition]
    paths = [image_paths[image_id] for image_id in rows["image_id"]]
    labels = torch.tensor(rows["dx"].map(class_to_idx).tolist(), device=device)

    # PyTorch expects the colour channels before the height and width.
    def read_image(path):
        return np.asarray(resize(load_image(path))).transpose(2, 0, 1)

    images = np.empty((len(rows), 3, *resize.size), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, image in enumerate(pool.map(read_image, paths, buffersize=24)):
            images[i] = image
    return torch.from_numpy(images).to(device), labels


# Apply a different rotation and up to 10% zoom to each padded square.
# Subtract the padding colour so new corners match the existing border.
def rotate_and_zoom(images, rotation):
    angle = 2 * torch.pi * rotation.flatten()
    zoom = 1 + 0.1 * torch.rand_like(angle)
    c, s = angle.cos() / zoom, angle.sin() / zoom
    zero = torch.zeros_like(angle)
    matrix = torch.stack([c, -s, zero, s, c, zero], dim=1).view(-1, 2, 3)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    fill = images.new_tensor(padding_colour, dtype=torch.float32).view(1, 3, 1, 1)
    rotated = F.grid_sample(images.float() - fill, grid, align_corners=False)
    return (rotated + fill).round().clamp(0, 255).to(torch.uint8)


# Draw separate flips, colour adjustments and rotations for every image.
# Batch operations keep the work on the GPU and leave the cached pixels unchanged.
def augment_batch(images, augmentation="standard"):
    h, v, rotation, brightness, contrast, order = torch.rand(
        6, len(images), 1, 1, 1, device=images.device
    )
    images = torch.where(h < 0.5, images.flip(-1), images)
    images = torch.where(v < 0.5, images.flip(-2), images)

    # Light augmentation keeps the original colours.
    if augmentation != "light":
        # Apply brightness either before or after contrast, as in ColorJitter.
        brightness = 0.9 + 0.2 * brightness
        contrast = 0.9 + 0.2 * contrast
        images = (images * torch.where(order < 0.5, brightness, 1.0)).clamp(0, 255).floor()

        # Match Pillow's integer greyscale conversion and rounded mean for contrast.
        red, green, blue = images.unbind(1)
        grey = ((19595 * red + 38470 * green + 7471 * blue + 32768) / 65536).floor()
        mean = (grey.mean((1, 2)) + 0.5).floor().view(-1, 1, 1, 1)
        images = (mean + (images - mean) * contrast).clamp(0, 255).floor()
        images = (images * torch.where(order < 0.5, 1.0, brightness)).clamp(0, 255)

    # Pad after colour changes so the border always keeps its original colour.
    padded = pad(images.to(torch.uint8))
    if augmentation == "strong":
        return rotate_and_zoom(padded, rotation)

    turns = (rotation * 4).floor()
    result = padded
    for k in (1, 2, 3):
        result = torch.where(turns == k, padded.rot90(k, (-2, -1)), result)
    return result


# Shuffle and augment training images on each pass. Validation keeps the saved
# row order so each prediction can be matched to the correct image ID.
def image_batches(data, batch_size, training, augmentation="standard"):
    images, labels = data
    order = (torch.randperm(len(images), device=device) if training
             else torch.arange(len(images), device=device))
    for indices in order.split(batch_size):
        batch = images.index_select(0, indices)
        batch = augment_batch(batch, augmentation) if training else pad(batch)
        yield prepare_batch(batch), labels[indices]
