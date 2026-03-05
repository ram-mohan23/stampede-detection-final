"""Utility helpers shared across the pipeline."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def numpy_to_native(value: Any) -> Any:
    """Convert NumPy scalars/arrays to JSON-serializable Python types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): numpy_to_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [numpy_to_native(v) for v in value]
    return value


def build_event(
    frame_index: int,
    crowd_count: float,
    max_cell_density: float,
    cluster_count: int,
    risk_level: str,
) -> Dict[str, Any]:
    """Create a standard event dictionary for logging and future streaming."""
    return {
        "frame_index": int(frame_index),
        "crowd_count": float(crowd_count),
        "max_cell_density": float(max_cell_density),
        "cluster_count": int(cluster_count),
        "risk_level": str(risk_level),
    }
