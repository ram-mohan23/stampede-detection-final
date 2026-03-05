"""DBSCAN clustering over high-density grid cells."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN


DBSCAN_EPS = 1.5
DBSCAN_MIN_SAMPLES = 2
DENSITY_THRESHOLD = 5.0


def count_density_clusters(
    grid: np.ndarray,
    density_threshold: float = DENSITY_THRESHOLD,
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> int:
    """Count high-density spatial clusters within the grid."""
    candidate_indices = np.argwhere(grid > density_threshold)
    if candidate_indices.shape[0] == 0:
        return 0

    clustering = DBSCAN(eps=eps, min_samples=min_samples)
    labels = clustering.fit_predict(candidate_indices)
    unique_labels = np.unique(labels[labels >= 0])
    return int(unique_labels.size)
