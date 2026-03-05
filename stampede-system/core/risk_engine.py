"""Rule-based crowd risk classification and refined stampede chance."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskThresholds:
    moderate_max_cell: float = 10.0
    high_max_cell: float = 20.0
    critical_max_cell: float = 35.0

    moderate_total_count: float = 120.0
    high_total_count: float = 250.0
    critical_total_count: float = 400.0

    moderate_clusters: int = 1
    high_clusters: int = 2
    critical_clusters: int = 3


RISK_THRESHOLDS = RiskThresholds()

# Enforce consistency: risk is explainability, chance is alert metric.
# Floors ensure severe explainability levels imply severe alert likelihood.
RISK_CHANCE_FLOORS = {
    "NORMAL": 0.05,
    "MODERATE": 0.35,
    "HIGH": 0.60,
    "CRITICAL": 0.80,
}


def compute_risk_level(
    max_cell_density: float,
    total_count: float,
    cluster_count: int,
    thresholds: RiskThresholds = RISK_THRESHOLDS,
) -> str:
    """Compute risk class from density statistics."""
    if (
        max_cell_density >= thresholds.critical_max_cell
        or total_count >= thresholds.critical_total_count
        or cluster_count >= thresholds.critical_clusters
    ):
        return "CRITICAL"

    if (
        max_cell_density >= thresholds.high_max_cell
        or total_count >= thresholds.high_total_count
        or cluster_count >= thresholds.high_clusters
    ):
        return "HIGH"

    if (
        max_cell_density >= thresholds.moderate_max_cell
        or total_count >= thresholds.moderate_total_count
        or cluster_count >= thresholds.moderate_clusters
    ):
        return "MODERATE"

    return "NORMAL"


def compute_refined_stampede_chance(
    risk_level: str,
    csrnet_score: float,
    dbscan_cluster_count: int,
    lstm_score: float,
) -> float:
    """Blend signals into final chance [0, 1] while enforcing risk->chance consistency."""
    normalized_risk = str(risk_level).upper()
    risk_baseline = {
        "NORMAL": 0.10,
        "MODERATE": 0.35,
        "HIGH": 0.65,
        "CRITICAL": 0.90,
    }.get(normalized_risk, 0.10)

    dbscan_score = min(1.0, max(0.0, float(dbscan_cluster_count) / 4.0))
    base_chance = (
        0.35 * float(csrnet_score)
        + 0.25 * dbscan_score
        + 0.30 * float(lstm_score)
        + 0.10 * risk_baseline
    )

    consistency_floor = RISK_CHANCE_FLOORS.get(normalized_risk, 0.05)
    return max(consistency_floor, min(1.0, base_chance))
