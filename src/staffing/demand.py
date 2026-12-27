"""Synthetic hourly contact demand."""

from __future__ import annotations

import math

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


def _daily_intensity_parameters(daily_intensity_cv: float) -> tuple[float, float] | None:
    if not isinstance(daily_intensity_cv, (int, float)) or isinstance(daily_intensity_cv, bool):
        raise TypeError("daily_intensity_cv must be a number")
    if not math.isfinite(daily_intensity_cv) or daily_intensity_cv < 0:
        raise ValueError("daily_intensity_cv must be finite and non-negative")
    if daily_intensity_cv == 0:
        return None
    cv = float(daily_intensity_cv)
    variance = cv * cv
    shape = 1.0 / variance
    if not math.isfinite(variance) or variance == 0 or not math.isfinite(shape) or shape == 0:
        raise ValueError("daily_intensity_cv is outside the supported numeric range")
    return shape, variance


def _day_positions(demand: pd.DataFrame) -> list[np.ndarray]:
    if "day" not in demand.columns:
        return [np.arange(len(demand), dtype=int)]
    return [
        np.asarray(positions, dtype=int)
        for positions in demand.groupby("day", sort=False, dropna=False).indices.values()
    ]


def _sample_demand_matrix(
    demand: pd.DataFrame,
    means: np.ndarray,
    *,
    scenarios: int,
    seed: int,
    daily_intensity_cv: float,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parameters = _daily_intensity_parameters(daily_intensity_cv)
    if parameters is None:
        return rng.poisson(means, size=(scenarios, len(demand)))

    shape, scale = parameters
    samples = np.empty((scenarios, len(demand)), dtype=np.int64)
    for positions in _day_positions(demand):
        intensity = rng.gamma(shape, scale, size=scenarios)
        with np.errstate(over="ignore", invalid="ignore"):
            rates = means[positions][None, :] * intensity[:, None]
        if not np.isfinite(rates).all():
            raise ValueError("daily intensity produced a non-finite Poisson rate")
        try:
            samples[:, positions] = rng.poisson(rates)
        except ValueError as exc:
            raise ValueError(
                "daily intensity produced a Poisson rate outside the supported range"
            ) from exc
    return samples


def simulate_realized(
    demand: pd.DataFrame,
    *,
    seed: int = 0,
    daily_intensity_cv: float = 0.0,
) -> pd.DataFrame:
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
    out = demand.copy()
    out["expected_volume"] = expected.astype(float)
    out["realized_volume"] = _sample_demand_matrix(
        demand,
        expected.to_numpy(dtype=float),
        scenarios=1,
        seed=seed,
        daily_intensity_cv=daily_intensity_cv,
    )[0]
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
    daily_intensity_cv: float = 0.0,
) -> np.ndarray:
    """Draw Poisson demand rows, optionally with one shared intensity per day.

    Each returned row is one simulated horizon. This function does not model
    dependence between days. With a positive ``daily_intensity_cv``, a
    Gamma-distributed multiplier with mean one and the given coefficient of
    variation is shared by all hours in a day. This preserves each hour's
    expected count and adds positive within-day dependence.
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
    return _sample_demand_matrix(
        demand,
        means,
        scenarios=scenarios,
        seed=seed,
        daily_intensity_cv=daily_intensity_cv,
    )
