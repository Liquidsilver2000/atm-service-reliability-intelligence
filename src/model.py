"""Time-aware synthetic ATM incident scoring and impact-weighted dispatch ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "vibration_rms",
    "temperature_c",
    "cash_utilization",
    "connectivity_loss_min",
    "recent_error_count",
]
TARGET = "incident_next_24h"


def generate_atm_telemetry(
    n_atms: int = 28, n_days: int = 60, random_state: int = 42
) -> pd.DataFrame:
    """Create fictional ATM sensor readings and near-horizon service outcomes."""
    if n_atms < 8 or n_days < 30:
        raise ValueError("Use at least 8 ATMs and 30 days of synthetic history.")
    rng = np.random.default_rng(random_state)
    periods = n_days * 4
    times = pd.date_range("2025-01-01", periods=periods, freq="6h", tz="UTC")
    rows: list[dict[str, object]] = []
    for atm_number in range(n_atms):
        impact = float(rng.integers(40, 240))
        vibration = np.clip(rng.gamma(2.0, 0.65, periods), 0, 8)
        temperature = np.clip(rng.normal(42, 8, periods) + vibration * 1.5, 10, 90)
        cash_utilization = rng.beta(2.2, 2.0, periods)
        connectivity_loss = rng.exponential(5.0, periods)
        errors = rng.poisson(0.8 + vibration * 0.22, periods)
        log_odds = (
            -5.5
            + vibration * 0.62
            + np.maximum(temperature - 50, 0) * 0.035
            + cash_utilization * 0.7
            + connectivity_loss * 0.045
            + errors * 0.34
        )
        probability = 1 / (1 + np.exp(-np.clip(log_odds, -12, 5)))
        labels = rng.binomial(1, probability)
        for index, event_time in enumerate(times):
            rows.append(
                {
                    "atm_id": f"ATM-{atm_number + 1:03d}",
                    "event_time": event_time,
                    "vibration_rms": round(float(vibration[index]), 4),
                    "temperature_c": round(float(temperature[index]), 2),
                    "cash_utilization": round(float(cash_utilization[index]), 4),
                    "connectivity_loss_min": round(float(connectivity_loss[index]), 2),
                    "recent_error_count": int(errors[index]),
                    "service_impact_weight": impact,
                    TARGET: int(labels[index]),
                }
            )
    return pd.DataFrame(rows).sort_values("event_time").reset_index(drop=True)


def evaluate_dispatch_queue(
    telemetry: pd.DataFrame, dispatch_slots: int = 12
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit on earlier readings and rank only the later time-based holdout."""
    if dispatch_slots < 1:
        raise ValueError("dispatch_slots must be at least 1.")
    ordered = telemetry.sort_values("event_time").reset_index(drop=True)
    cutoff_index = int(len(ordered) * 0.70)
    cutoff_time = ordered.loc[cutoff_index, "event_time"]
    train = ordered[ordered["event_time"] < cutoff_time]
    test = ordered[ordered["event_time"] >= cutoff_time].copy()
    if train[TARGET].nunique() != 2 or test[TARGET].nunique() != 2:
        raise ValueError("Both temporal partitions must contain incident and non-incident rows.")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=500, random_state=42),
    )
    model.fit(train[FEATURES], train[TARGET])
    test["incident_risk_score"] = model.predict_proba(test[FEATURES])[:, 1]
    test["impact_weighted_priority"] = (
        test["incident_risk_score"] * test["service_impact_weight"]
    )
    ranked = test.sort_values("impact_weighted_priority", ascending=False).copy()
    ranked["dispatch_rank"] = np.arange(1, len(ranked) + 1)
    ranked["selected_for_dispatch"] = ranked["dispatch_rank"] <= min(
        dispatch_slots, len(ranked)
    )
    selected_labels = ranked.loc[ranked["selected_for_dispatch"], TARGET]
    positive_count = max(int(ranked[TARGET].sum()), 1)
    metrics = {
        "holdout_average_precision": float(
            average_precision_score(ranked[TARGET], ranked["incident_risk_score"])
        ),
        "holdout_roc_auc": float(
            roc_auc_score(ranked[TARGET], ranked["incident_risk_score"])
        ),
        "holdout_incident_rate": float(ranked[TARGET].mean()),
        "dispatch_precision": float(selected_labels.mean()),
        "dispatch_recall": float(selected_labels.sum() / positive_count),
        "dispatch_slots": float(ranked["selected_for_dispatch"].sum()),
    }
    return ranked, metrics
