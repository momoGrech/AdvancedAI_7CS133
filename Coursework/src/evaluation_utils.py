# Shared validation results and plots for comparing HAM10000 classifiers.

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
    f1_score, recall_score,
)

from data_utils import classes, class_to_idx, device
from training_utils import fold_data, run_epoch


# Use diagnosis codes in the exported tables so models can be compared by image ID.
# The probability columns follow the same class order as the integer targets.
def prediction_table(fold, image_ids, targets, probs):
    table = pd.DataFrame({
        "fold": fold,
        "image_id": image_ids,
        "true": classes[targets],
        "predicted": classes[probs.argmax(axis=1)],
    })
    table[[f"prob_{label}" for label in classes]] = probs
    return table


# Reload the best checkpoint and predict only the images held out in this fold.
# Validation batches follow the metadata order, including the last partial batch.
def predict_fold(model, cache, train, fold, checkpoint_dir, batch_size):
    checkpoint = checkpoint_dir / f"{fold}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    val_data = fold_data(cache, train[fold], "validation")
    _, _, targets, probs = run_epoch(model, val_data, batch_size)
    image_ids = train.loc[train[fold] == "validation", "image_id"].to_numpy()
    return prediction_table(fold, image_ids, targets, probs)


# Score one validation fold. Report melanoma sensitivity separately because
# the average across all seven diagnoses can hide missed melanoma cases.
def validation_scores(predictions):
    y_true, y_pred = predictions["true"], predictions["predicted"]
    recalls = recall_score(y_true, y_pred, average=None, labels=classes)
    return pd.Series({
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro-F1": f1_score(y_true, y_pred, average="macro"),
        "Melanoma recall": recalls[class_to_idx["mel"]],
        "Accuracy": accuracy_score(y_true, y_pred),
    })


# Keep fold scores numeric and retain all seven probabilities for later threshold
# selection. A separate file pair for each model avoids overwriting other results.
def save_results(model_name, scores, predictions, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(results_dir / f"{model_name}_metrics.csv", index_label="fold")
    predictions.to_csv(results_dir / f"{model_name}_predictions.csv", index=False)


# Display the training and validation curves together for each fold. The dashed
# line marks the checkpoint used for comparison, even if training continued.
def plot_learning_curves(histories, best_epochs):
    fig, axes = plt.subplots(2, len(histories), figsize=(14, 5), sharex="col",
                             sharey="row", squeeze=False, layout="constrained")
    for col, (fold, history) in enumerate(histories.items()):
        axes[0, col].set_title(fold.replace("_", " ").title())
        axes[1, col].set_xlabel("Epoch")
        for row, metric in enumerate(["loss", "BA"]):
            ax = axes[row, col]
            ax.plot(history.index, history[f"Train {metric}"], label="Training", color="#157775")
            ax.plot(history.index, history[f"Validation {metric}"], label="Validation", color="#C35B26")
            ax.axvline(best_epochs[fold], color="grey", linestyle="--", label="Best epoch")

    axes[0, 0].set_ylabel("Cross-entropy")
    axes[1, 0].set_ylabel("Balanced accuracy")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    plt.show()


# Normalise each row by the number of images with that true diagnosis.
# The diagonal gives the same per-class recalls as the bars on the right.
def plot_class_results(predictions):
    y_true, y_pred = predictions["true"], predictions["predicted"]
    recalls = recall_score(y_true, y_pred, average=None, labels=classes)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=classes, normalize="true",
        cmap="Blues", values_format=".2f", colorbar=False, ax=ax1,
    )
    ax1.set_title("Proportion of each true diagnosis")
    colours = ["#C35B26" if label == "mel" else "#157775" for label in classes]
    bars = ax2.barh(classes, recalls, color=colours)
    ax2.bar_label(bars, labels=[f"{v:.1%}" for v in recalls], padding=4)
    ax2.set(title="Recall by diagnosis", xlabel="Recall", xlim=(0, 1.15))
    ax2.invert_yaxis()
    plt.show()
