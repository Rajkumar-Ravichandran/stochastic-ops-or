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
    rng = np.random.default_rng(seed)
    out = demand.copy()
    out["realized_volume"] = rng.poisson(out["expected_volume"].astype(float))
    return out
