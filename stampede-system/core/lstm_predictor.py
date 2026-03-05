"""Torch LSTM training utilities for risk forecasting."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from core.event_logger import DEFAULT_LOG_FILE

DEFAULT_LSTM_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "risk_lstm.pt"


class RiskLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last = output[:, -1, :]
        return self.head(last)


def build_lstm_model(input_shape: Tuple[int, int]) -> RiskLSTM:
    return RiskLSTM(input_size=input_shape[1], hidden_size=64)


def prepare_sequences(
    events: Sequence[Dict[str, object]], sequence_length: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences and labels from event history."""
    if len(events) <= sequence_length:
        return np.empty((0, sequence_length, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    features = np.asarray(
        [
            [
                float(event.get("crowd_count", 0.0)),
                float(event.get("max_cell_density", 0.0)),
                float(event.get("cluster_count", 0.0)),
                float(event.get("csrnet_score", 0.0)),
            ]
            for event in events
        ],
        dtype=np.float32,
    )

    labels = np.asarray(
        [1.0 if float(event.get("stampede_chance", 0.0)) >= 0.6 else 0.0 for event in events],
        dtype=np.float32,
    )

    sequences: List[np.ndarray] = []
    targets: List[float] = []
    total_sequences = features.shape[0] - sequence_length
    for idx in range(total_sequences):
        sequences.append(features[idx : idx + sequence_length])
        targets.append(float(labels[idx + sequence_length]))

    return np.asarray(sequences, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def _load_events(log_file: Path) -> List[Dict[str, object]]:
    if not log_file.exists():
        return []

    events: List[Dict[str, object]] = []
    with log_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def train_lstm_model(
    log_file: Path = DEFAULT_LOG_FILE,
    sequence_length: int = 10,
    epochs: int = 10,
    batch_size: int = 16,
    output_model_path: Path = DEFAULT_LSTM_MODEL_PATH,
):
    """Train LSTM model on logged event history and save as .pt."""
    events = _load_events(log_file)
    x_data, y_data = prepare_sequences(events, sequence_length=sequence_length)
    if x_data.shape[0] == 0:
        raise ValueError("Not enough event data to train LSTM model.")

    split_idx = max(1, int(0.8 * x_data.shape[0]))
    x_train, x_val = x_data[:split_idx], x_data[split_idx:]
    y_train, y_val = y_data[:split_idx], y_data[split_idx:]
    if x_val.shape[0] == 0:
        x_val, y_val = x_train, y_train

    model = build_lstm_model((x_data.shape[1], x_data.shape[2]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    x_train_t = torch.tensor(x_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    x_val_t = torch.tensor(x_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32)

    history = {"loss": [], "val_accuracy": []}

    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(x_train_t.size(0))
        for i in range(0, x_train_t.size(0), batch_size):
            indices = permutation[i : i + batch_size]
            xb = x_train_t[indices]
            yb = y_train_t[indices]

            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t)
            val_preds = (torch.sigmoid(val_logits) >= 0.5).float()
            val_acc = float((val_preds.eq(y_val_t)).float().mean().item())
            history["loss"].append(float(loss.item()))
            history["val_accuracy"].append(val_acc)

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": x_data.shape[2],
            "sequence_length": sequence_length,
        },
        str(output_model_path),
    )
    return model, history


class LSTMRiskPredictor:
    """Streaming wrapper for LSTM-based stampede chance prediction."""

    def __init__(self, model_path: Path = DEFAULT_LSTM_MODEL_PATH, sequence_length: int = 10) -> None:
        self.sequence_length = int(sequence_length)
        self.model_path = model_path
        self.buffer: Deque[np.ndarray] = deque(maxlen=self.sequence_length)
        self.model = self._load_model()

    def _load_model(self):
        if not self.model_path.exists():
            return None
        checkpoint = torch.load(str(self.model_path), map_location="cpu")
        input_size = int(checkpoint.get("input_size", 4))
        model = RiskLSTM(input_size=input_size, hidden_size=64)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        self.sequence_length = int(checkpoint.get("sequence_length", self.sequence_length))
        self.buffer = deque(maxlen=self.sequence_length)
        return model

    def predict(self, feature_vector: np.ndarray) -> float:
        self.buffer.append(feature_vector.astype(np.float32))
        if self.model is None or len(self.buffer) < self.sequence_length:
            return 0.0

        x_data = torch.tensor(np.asarray([list(self.buffer)], dtype=np.float32), dtype=torch.float32)
        with torch.no_grad():
            prediction = torch.sigmoid(self.model(x_data)).cpu().numpy()
        return float(prediction[0][0])
