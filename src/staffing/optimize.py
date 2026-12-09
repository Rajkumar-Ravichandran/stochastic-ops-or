"""MILP staffing baseline from expected demand."""

from __future__ import annotations

import pandas as pd
import pulp


def solve_staffing(
    demand: pd.DataFrame,
    *,
    agents_per_contact: float = 0.08,
    max_agents: int = 50,
    cost_per_agent_hour: float = 35.0,
    backlog_cost: float = 4.0,
) -> tuple[pd.DataFrame, dict]:
    """Minimize cost + penalty for unmet volume each hour."""
    idx = list(range(len(demand)))
    prob = pulp.LpProblem("staffing", pulp.LpMinimize)
    agents = pulp.LpVariable.dicts("agents", idx, lowBound=0, upBound=max_agents, cat="Integer")
    shortfall = pulp.LpVariable.dicts("shortfall", idx, lowBound=0, cat="Continuous")

    contacts_per_agent = 1.0 / agents_per_contact
    for i in idx:
        vol = float(demand.iloc[i]["expected_volume"])
        prob += shortfall[i] >= vol - agents[i] * contacts_per_agent

    prob += pulp.lpSum(agents[i] * cost_per_agent_hour + shortfall[i] * backlog_cost for i in idx)

    highs = pulp.HiGHS(msg=False)
    solver = highs if highs.available() else pulp.PULP_CBC_CMD(msg=False)
    prob.solve(solver)
    schedule = demand.copy()
    schedule["agents"] = [int(pulp.value(agents[i]) or 0) for i in idx]
    schedule["shortfall_plan"] = [float(pulp.value(shortfall[i]) or 0) for i in idx]
    meta = {
        "objective": float(pulp.value(prob.objective)),
        "status": pulp.LpStatus[prob.status],
        "solver": solver.name,
    }
    return schedule, meta


def simulate_service_level(
    schedule: pd.DataFrame,
    realized: pd.DataFrame,
    *,
    agents_per_contact: float = 0.08,
) -> dict:
    cap = schedule["agents"] * (1.0 / agents_per_contact)
    short = (realized["realized_volume"] - cap).clip(lower=0)
    met = realized["realized_volume"] - short
    sl = float((met / realized["realized_volume"].clip(lower=1)).mean())
    return {
        "service_level": sl,
        "total_shortfall": float(short.sum()),
        "total_agents_hours": int(schedule["agents"].sum()),
    }
