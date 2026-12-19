"""Training loop, prediction and metrics for the defect classifiers."""

import os
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from tqdm.auto import tqdm


def save_json(data, path):
    """Save a dict to a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def predict(model, loader, device):
    """Run the model on all batches without gradients.

    Returns logits and true labels, both as CPU tensors of shape (n_candies, n_defects).
    Use torch.sigmoid(logits) to get probabilities.
    """
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for x, lengths, y in loader:
            x = x.to(device)
            logits = model(x, lengths)
            all_logits.append(logits.cpu())
            all_labels.append(y)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    return logits, labels


def compute_metrics(y_true, y_prob, threshold):
    """Precision, recall and F1 per defect, macro F1 and exact match.

    y_true and y_prob are numpy arrays of shape (n_candies, n_defects).
    Exact match is the fraction of candies with all defects predicted correctly.
    """
    y_pred = (y_prob >= threshold).astype(np.float32)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    correct_candies = 0
    for i in range(len(y_true)):
        if np.array_equal(y_true[i], y_pred[i]):
            correct_candies += 1
    metrics = {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "macro_f1": float(np.mean(f1)),
        "exact_match": correct_candies / len(y_true),
    }
    return metrics


def train(model, train_loader, val_loader, config, output_dir, device):
    """Train the model and keep the weights of the epoch with the best validation macro F1.

    Saves config.json, history.json and model_best.pt to output_dir.
    After training the best weights are loaded back into the model.
    Returns the history dict.
    """
    os.makedirs(output_dir, exist_ok=True)
    save_json(config, os.path.join(output_dir, "config.json"))

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = nn.BCEWithLogitsLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
        "val_exact_match": [],
        "val_f1": [],
    }
    best_f1 = -1.0
    best_epoch = 0
    best_path = os.path.join(output_dir, "model_best.pt")

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum = 0.0
        n_seen = 0
        progress = tqdm(train_loader, desc="epoch " + str(epoch), leave=False)
        for x, lengths, y in progress:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = loss_fn(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            loss_sum += loss.item() * len(y)
            n_seen += len(y)
            progress.set_postfix(loss=loss_sum / n_seen, refresh=False)
        train_loss = loss_sum / n_seen

        val_logits, val_labels = predict(model, val_loader, device)
        val_loss = loss_fn(val_logits, val_labels).item()
        val_prob = torch.sigmoid(val_logits).numpy()
        val_metrics = compute_metrics(val_labels.numpy(), val_prob, config["threshold"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        history["val_exact_match"].append(val_metrics["exact_match"])
        history["val_f1"].append(val_metrics["f1"])
        save_json(history, os.path.join(output_dir, "history.json"))

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)

        f1_text = ""
        for value in val_metrics["f1"]:
            f1_text += " " + format(value, ".3f")
        print(
            "epoch", epoch,
            "| train loss", format(train_loss, ".4f"),
            "| val loss", format(val_loss, ".4f"),
            "| val macro F1", format(val_metrics["macro_f1"], ".4f"),
            "| exact match", format(val_metrics["exact_match"], ".4f"),
            "| F1 per defect" + f1_text,
        )

    model.load_state_dict(torch.load(best_path, map_location=device))
    print("best epoch", best_epoch, "with val macro F1", format(best_f1, ".4f"))
    return history
