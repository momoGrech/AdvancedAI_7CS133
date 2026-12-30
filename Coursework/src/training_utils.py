# Shared training steps for image classifiers using the same HAM10000 folds.

import pandas as pd
import torch
from sklearn.metrics import (
    balanced_accuracy_score, log_loss, precision_recall_fscore_support, roc_auc_score,
)
from torch import nn

from data_utils import calculate_class_weights, class_to_idx, device, image_batches


# The cache follows the row order of the full training set. Apply one mask to both
# tensors to select a fold's training or validation images with their diagnoses.
def fold_data(cache, split, partition):
    images, labels = cache
    mask = torch.tensor((split == partition).to_numpy(), device=device)
    return images[mask], labels[mask]


# Run one pass through a partition. Supplying an optimiser enables augmentation,
# dropout and weight updates. Validation keeps the model fixed and skips gradients.
def run_epoch(model, data, batch_size, criterion=None, optimizer=None, scaler=None,
              augmentation="standard"):
    training = optimizer is not None
    model.train(training)
    targets, probabilities = [], []

    for images, labels in image_batches(data, batch_size, training, augmentation):
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images)
            if training:
                loss = criterion(logits, labels)

        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # Keep the small prediction tensors on the GPU until the end of the epoch.
        targets.append(labels)
        probabilities.append(logits.detach().float().softmax(dim=1))

    # Report unweighted loss for comparable curves. Only training uses weighted loss.
    y_true = torch.cat(targets).cpu().numpy()
    probs = torch.cat(probabilities).cpu().numpy()
    loss_value = log_loss(y_true, probs)
    balanced_acc = balanced_accuracy_score(y_true, probs.argmax(axis=1))
    return loss_value, balanced_acc, y_true, probs


# Count a melanoma prediction only when it wins the seven-class decision.
# ROC-AUC uses the melanoma probability to rank all images, regardless of the winner.
def melanoma_metrics(targets, probs):
    mel = class_to_idx["mel"]
    actual = targets == mel
    predicted = probs.argmax(axis=1) == mel
    precision, sensitivity, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", zero_division=0
    )
    return {
        "Melanoma sensitivity": sensitivity,
        "Melanoma precision": precision,
        "Melanoma F1": f1,
        "Melanoma ROC-AUC": roc_auc_score(actual, probs[:, mel]),
    }


# Train a fresh model supplied by the notebook. Recompute the class weights and
# reset early stopping for each fold. With no tolerance, the highest BA wins.
def train_fold(model, optimizer, cache, train, fold, checkpoint_dir,
               batch_size, max_epochs, patience, track_melanoma=False, ba_tolerance=None,
               augmentation="standard"):
    train_data = fold_data(cache, train[fold], "train")
    val_data = fold_data(cache, train[fold], "validation")
    criterion = nn.CrossEntropyLoss(weight=calculate_class_weights(train, fold))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"{fold}.pt"
    candidates = {}
    history = []
    best_score = -1

    for epoch in range(1, max_epochs + 1):
        # Only the training batches use the trial's augmentation setting.
        train_loss, train_acc, _, _ = run_epoch(
            model, train_data, batch_size, criterion, optimizer, scaler, augmentation
        )
        val_loss, val_acc, targets, probs = run_epoch(model, val_data, batch_size)
        row = {
            "Epoch": epoch, "Train loss": train_loss, "Validation loss": val_loss,
            "Train BA": train_acc, "Validation BA": val_acc,
        }
        if track_melanoma or ba_tolerance is not None:
            row.update(melanoma_metrics(targets, probs))
        history.append(row)

        # Only a new peak in balanced accuracy resets the early stopping clock.
        if val_acc > best_score:
            peak_epoch, best_score = epoch, val_acc
            if ba_tolerance is None:
                torch.save(model.state_dict(), checkpoint)

        # The cutoff can only rise. Keep independent CPU copies of potential
        # winners until the final cutoff is known, without using extra GPU memory.
        if ba_tolerance is not None and val_acc >= best_score - ba_tolerance:
            candidates[epoch] = {
                name: value.to("cpu", copy=True) for name, value in model.state_dict().items()
            }

        if epoch - peak_epoch >= patience:
            break

    curves = pd.DataFrame(history).set_index("Epoch")
    if ba_tolerance is None:
        return curves, peak_epoch

    # Option D uses the final peak, then breaks sensitivity ties with higher BA.
    eligible = curves[curves["Validation BA"] >= best_score - ba_tolerance]
    selected = eligible.sort_values(["Melanoma sensitivity", "Validation BA"], ascending=False).index[0]
    torch.save(candidates[selected], checkpoint)
    return curves, int(selected)
