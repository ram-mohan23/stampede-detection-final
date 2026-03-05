"""Density map and grid conversion utilities."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def resize_density_map(density_map: np.ndarray, frame_shape: Tuple[int, int, int]) -> np.ndarray:
    """Resize the density map to frame size while preserving total count."""
    target_h, target_w = frame_shape[:2]

    safe_density = np.maximum(density_map.astype(np.float32), 0.0)
    resized = cv2.resize(safe_density, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    resized = np.maximum(resized, 0.0)

    source_sum = float(np.sum(safe_density, dtype=np.float64))
    resized_sum = float(np.sum(resized, dtype=np.float64))
    if resized_sum > 0.0:
        resized = resized * (source_sum / resized_sum)

    return np.maximum(resized, 0.0).astype(np.float32)


def build_density_grid(
    density_resized: np.ndarray,
    grid_rows: int = 8,
    grid_cols: int = 8,
) -> np.ndarray:
    """Aggregate the resized density map into a fixed-size spatial grid."""
    h, w = density_resized.shape
    row_edges = np.linspace(0, h, grid_rows + 1, dtype=np.int32)
    col_edges = np.linspace(0, w, grid_cols + 1, dtype=np.int32)

    grid = np.zeros((grid_rows, grid_cols), dtype=np.float32)
    for row in range(grid_rows):
        for col in range(grid_cols):
            r0, r1 = row_edges[row], row_edges[row + 1]
            c0, c1 = col_edges[col], col_edges[col + 1]
            block = density_resized[r0:r1, c0:c1]
            grid[row, col] = np.sum(block, dtype=np.float32)

    return np.maximum(grid, 0.0)


def compute_density_and_grid(
    density_map: np.ndarray,
    frame_shape: Tuple[int, int, int],
    grid_rows: int = 8,
    grid_cols: int = 8,
):
    """Return (grid, total_count, resized_density)."""
    resized_density = resize_density_map(density_map, frame_shape)
    grid = build_density_grid(resized_density, grid_rows=grid_rows, grid_cols=grid_cols)
    total_count = max(0.0, float(np.sum(resized_density, dtype=np.float64)))
    return grid, total_count, resized_density
