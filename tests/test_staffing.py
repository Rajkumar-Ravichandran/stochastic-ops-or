import pandas as pd

from staffing.demand import generate_hourly_demand, simulate_realized
from staffing.optimize import simulate_service_level, solve_staffing


def test_optimizer_feasible() -> None:
    d = generate_hourly_demand(3, seed=1)
    sched, meta = solve_staffing(d, max_agents=100)
    assert meta["status"] == "Optimal"
    assert sched["agents"].max() > 0


def test_mc_service_level_in_range() -> None:
    d = generate_hourly_demand(7, seed=2)
    sched, _ = solve_staffing(d, max_agents=80)
    r = simulate_realized(d, seed=3)
    sl = simulate_service_level(sched, r)
    assert 0.0 <= sl["service_level"] <= 1.0


def test_backlog_penalty_trades_off_against_staffing_cost() -> None:
    demand = pd.DataFrame({"expected_volume": [12.5]})

    low_penalty, _ = solve_staffing(demand, backlog_cost=2.0)
    high_penalty, _ = solve_staffing(demand, backlog_cost=4.0)

    assert low_penalty.loc[0, "agents"] == 0
    assert high_penalty.loc[0, "agents"] == 1
    assert high_penalty.loc[0, "shortfall_plan"] == 0


def test_max_agents_cap_allows_planned_shortfall() -> None:
    demand = pd.DataFrame({"expected_volume": [100.0]})

    schedule, meta = solve_staffing(demand, max_agents=2)

    assert meta["status"] == "Optimal"
    assert schedule.loc[0, "agents"] == 2
    assert schedule.loc[0, "shortfall_plan"] == 75
