"""Train CSRNet+DBSCAN pipeline and LSTM using CrowdControl dataset and event logs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from core.csrnet_dbscan_trainer import train_csrnet_classifier, train_dbscan_calibrator
from core.event_logger import DEFAULT_LOG_FILE, log_event
from core.lstm_predictor import train_lstm_model


def _seed_events_from_labels(labels_csv: Path, max_samples: int, log_file: Path = DEFAULT_LOG_FILE) -> int:
    """Create seed event history from labels so LSTM can be trained after static-image training."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("", encoding="utf-8")

    rows = []
    with labels_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)

    positives = [row for row in rows if int(row["Target"]) == 1]
    negatives = [row for row in rows if int(row["Target"]) == 0]
    if max_samples > 0:
        half = max_samples // 2
        positives = positives[:half]
        negatives = negatives[: max_samples - half]
    rows = []
    max_len = max(len(positives), len(negatives))
    for i in range(max_len):
        if i < len(positives):
            rows.append(positives[i])
        if i < len(negatives):
            rows.append(negatives[i])

    seeded = 0
    for idx, row in enumerate(rows):
        target = int(row["Target"])
        crowd_count = 280.0 if target == 1 else 75.0
        max_cell_density = 26.0 if target == 1 else 7.5
        cluster_count = 2 if target == 1 else 0
        risk_level = "HIGH" if target == 1 else "NORMAL"
        stampede_chance = 0.78 if target == 1 else 0.12
        event = {
            "frame_index": idx,
            "crowd_count": crowd_count,
            "max_cell_density": max_cell_density,
            "cluster_count": cluster_count,
            "risk_level": risk_level,
            "csrnet_score": stampede_chance,
            "lstm_score": 0.0,
            "stampede_chance": stampede_chance,
        }
        log_event(event, log_file=log_file)
        seeded += 1
    return seeded


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CSRNet, DBSCAN calibrator, and LSTM for stampede chance prediction")
    parser.add_argument("--dataset-root", required=True, help="Path to CrowdControl dataset root containing images/ and labels.csv")
    parser.add_argument("--epochs", type=int, default=3, help="CSRNet classifier fine-tuning epochs")
    parser.add_argument("--lstm-epochs", type=int, default=5, help="LSTM training epochs")
    parser.add_argument("--max-samples", type=int, default=400, help="Max number of dataset samples for quick local training")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    images_dir = dataset_root / "images"
    labels_csv = dataset_root / "labels.csv"

    csr_acc = train_csrnet_classifier(
        images_dir=images_dir,
        labels_csv=labels_csv,
        epochs=args.epochs,
        max_samples=args.max_samples,
    )
    dbscan_acc = train_dbscan_calibrator(
        images_dir=images_dir,
        labels_csv=labels_csv,
        max_samples=args.max_samples,
    )

    print("CSRNet validation accuracy: {:.4f}".format(csr_acc))
    print("CSRNet+DBSCAN calibrator test accuracy: {:.4f}".format(dbscan_acc))

    seeded_events = _seed_events_from_labels(labels_csv=labels_csv, max_samples=args.max_samples)
    print("Seeded {} events for LSTM training".format(seeded_events))

    _, lstm_history = train_lstm_model(epochs=args.lstm_epochs)
    print("LSTM training finished. Last val_accuracy: {}".format(lstm_history.get("val_accuracy", [None])[-1]))


if __name__ == "__main__":
    main()
