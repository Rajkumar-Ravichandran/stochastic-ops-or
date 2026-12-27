"""Synthetic hourly contact demand."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_hourly_demand(
    days: int = 14,
    *,
    seed: int = 0,
) -> pd.DataFrame:
    if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
        raise ValueError("days must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for d in range(days):
        for h in range(24):
            base = 40 + 30 * np.sin((h - 9) * np.pi / 12)
            noise = rng.normal(0, 8)
            volume = max(5.0, base + noise + (15 if 9 <= h <= 17 else 0))
            rows.append({"day": d, "hour": h, "expected_volume": volume})
    return pd.DataFrame(rows)


def simulate_realized(demand: pd.DataFrame, *, seed: int = 0) -> pd.DataFrame:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if "expected_volume" not in demand.columns:
        raise ValueError("demand must include an 'expected_volume' column")
    if demand.empty:
        raise ValueError("demand must include at least one row")
    expected = pd.to_numeric(demand["expected_volume"], errors="coerce")
    if (
        expected.isna().any()
        or not np.isfinite(expected.to_numpy(dtype=float)).all()
        or (expected < 0).any()
    ):
        raise ValueError("expected_volume must contain finite non-negative numbers")
    rng = np.random.default_rng(seed)
    out = demand.copy()
    out["expected_volume"] = expected.astype(float)
    out["realized_volume"] = rng.poisson(expected.astype(float))
    return out


def estimate_hourly_demand_quantile(
    demand: pd.DataFrame,
    *,
    planning_scenarios: int,
    quantile: float,
    seed: int = 0,
) -> np.ndarray:
    """Estimate a marginal hourly demand quantile from Poisson scenarios.

    The output follows input row order. ``method="higher"`` selects an
    observed integer demand value and avoids interpolation between counts.
    This is a per-hour target, not a joint full-day service guarantee.
    """
    if (
        not isinstance(planning_scenarios, int)
        or isinstance(planning_scenarios, bool)
        or planning_scenarios <= 0
    ):
        raise ValueError("planning_scenarios must be a positive integer")
    if not isinstance(quantile, (int, float)) or isinstance(quantile, bool):
        raise TypeError("quantile must be a number")
    if not np.isfinite(quantile) or not 0 < quantile <= 1:
        raise ValueError("quantile must be finite and in the range (0, 1]")
    samples = sample_hourly_demand_scenarios(
        demand,
        scenarios=planning_scenarios,
        seed=seed,
    )
    return np.quantile(samples, quantile, axis=0, method="higher").astype(np.int64)


def sample_hourly_demand_scenarios(
    demand: pd.DataFrame,
    *,
    scenarios: int,
    seed: int = 0,
) -> np.ndarray:
    """Draw independent Poisson demand rows in input order.

    Each returned row is one simulated horizon. This function does not model
    dependence between hours or days.
    """
    if not isinstance(demand, pd.DataFrame):
        raise TypeError("demand must be a pandas DataFrame")
    if "expected_volume" not in demand.columns:
        raise ValueError("demand must include an 'expected_volume' column")
    if demand.empty:
        raise ValueError("demand must include at least one row")
    if not isinstance(scenarios, int) or isinstance(scenarios, bool) or scenarios <= 0:
        raise ValueError("scenarios must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    expected = pd.to_numeric(demand["expected_volume"], errors="coerce")
    means = expected.to_numpy(dtype=float)
    if expected.isna().any() or not np.isfinite(means).all() or (means < 0).any():
        raise ValueError("expected_volume must contain finite non-negative numbers")
    rng = np.random.default_rng(seed)
    return rng.poisson(means, size=(scenarios, len(demand)))
