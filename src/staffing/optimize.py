"""MILP staffing baseline from expected demand."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pulp

DEFAULT_AGENTS_PER_CONTACT = 0.08


def solve_staffing(
    demand: pd.DataFrame,
    *,
    agents_per_contact: float = DEFAULT_AGENTS_PER_CONTACT,
    max_agents: int = 50,
    cost_per_agent_hour: float = 35.0,
    backlog_cost: float = 4.0,
) -> tuple[pd.DataFrame, dict]:
    """Minimize cost + penalty for unmet volume each hour."""
    if not isinstance(agents_per_contact, (int, float)) or isinstance(agents_per_contact, bool):
        raise TypeError("agents_per_contact must be a number")
    if not math.isfinite(agents_per_contact) or agents_per_contact <= 0:
        raise ValueError("agents_per_contact must be a finite positive number")
    if not isinstance(max_agents, int) or isinstance(max_agents, bool) or max_agents < 0:
        raise ValueError("max_agents must be a non-negative integer")
    for name, value in (
        ("cost_per_agent_hour", cost_per_agent_hour),
        ("backlog_cost", backlog_cost),
    ):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"{name} must be a number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if "expected_volume" not in demand.columns:
        raise ValueError("demand must include an 'expected_volume' column")
    if demand.empty:
        raise ValueError("demand must include at least one row")
    volumes = pd.to_numeric(demand["expected_volume"], errors="coerce")
    if (
        volumes.isna().any()
        or not np.isfinite(volumes.to_numpy(dtype=float)).all()
        or (volumes < 0).any()
    ):
        raise ValueError("expected_volume must contain finite non-negative numbers")
    demand = demand.copy()
    demand["expected_volume"] = volumes.astype(float)

    idx = list(range(len(demand)))
    prob = pulp.LpProblem("staffing", pulp.LpMinimize)
    agents = pulp.LpVariable.dicts("agents", idx, lowBound=0, upBound=max_agents, cat="Integer")
    shortfall = pulp.LpVariable.dicts("shortfall", idx, lowBound=0, cat="Continuous")

    contacts_per_agent = 1.0 / agents_per_contact
    if not math.isfinite(contacts_per_agent):
        raise ValueError("agents_per_contact is too small to produce finite capacity")
    for i in idx:
        vol = float(demand.iloc[i]["expected_volume"])
        prob += shortfall[i] >= vol - agents[i] * contacts_per_agent

    prob += pulp.lpSum(agents[i] * cost_per_agent_hour + shortfall[i] * backlog_cost for i in idx)

    highs = pulp.HiGHS(msg=False)
    solver = highs if highs.available() else pulp.PULP_CBC_CMD(msg=False)
    prob.solve(solver)
    status = pulp.LpStatus.get(prob.status, f"Unknown ({prob.status})")
    if status != "Optimal":
        raise RuntimeError(f"staffing optimization did not find an optimal schedule: {status}")
    schedule = demand.copy()
    schedule["agents"] = [int(pulp.value(agents[i]) or 0) for i in idx]
    schedule["shortfall_plan"] = [float(pulp.value(shortfall[i]) or 0) for i in idx]
    meta = {
        "objective": float(pulp.value(prob.objective)),
        "status": status,
        "solver": solver.name,
    }
    return schedule, meta


def simulate_service_level(
    schedule: pd.DataFrame,
    realized: pd.DataFrame,
    *,
    agents_per_contact: float = DEFAULT_AGENTS_PER_CONTACT,
) -> dict:
    """Return contact-weighted service level and total unserved volume."""
    if not isinstance(agents_per_contact, (int, float)) or isinstance(agents_per_contact, bool):
        raise TypeError("agents_per_contact must be a number")
    if not math.isfinite(agents_per_contact) or agents_per_contact <= 0:
        raise ValueError("agents_per_contact must be a finite positive number")
    if "agents" not in schedule.columns:
        raise ValueError("schedule must include an 'agents' column")
    if "realized_volume" not in realized.columns:
        raise ValueError("realized must include a 'realized_volume' column")
    if not schedule.index.equals(realized.index):
        raise ValueError("schedule and realized rows must have matching indexes")
    key_columns = [column for column in ("day", "hour") if column in schedule or column in realized]
    if any(column not in schedule or column not in realized for column in key_columns):
        raise ValueError("schedule and realized rows must have matching day/hour columns")
    if any(
        not schedule[column].reset_index(drop=True).equals(realized[column].reset_index(drop=True))
        for column in key_columns
    ):
        raise ValueError("schedule and realized rows must have matching day/hour values")
    if schedule.empty:
        raise ValueError("schedule must include at least one row")
    agents = pd.to_numeric(schedule["agents"], errors="coerce")
    if (
        agents.isna().any()
        or not np.isfinite(agents.to_numpy(dtype=float)).all()
        or (agents < 0).any()
        or (agents % 1 != 0).any()
    ):
        raise ValueError("agents must contain finite non-negative integers")
    volumes = pd.to_numeric(realized["realized_volume"], errors="coerce")
    if (
        volumes.isna().any()
        or not np.isfinite(volumes.to_numpy(dtype=float)).all()
        or (volumes < 0).any()
    ):
        raise ValueError("realized_volume must contain finite non-negative numbers")
    realized = realized.copy()
    realized["realized_volume"] = volumes.astype(float)
    contacts_per_agent = 1.0 / agents_per_contact
    if not math.isfinite(contacts_per_agent):
        raise ValueError("agents_per_contact is too small to produce finite capacity")
    cap = agents * contacts_per_agent
    short = (realized["realized_volume"] - cap).clip(lower=0)
    met = realized["realized_volume"] - short
    total_volume = float(realized["realized_volume"].sum())
    sl = float(met.sum() / total_volume) if total_volume > 0 else 1.0
    return {
        "service_level": sl,
        "total_shortfall": float(short.sum()),
        "total_agents_hours": int(agents.sum()),
    }
