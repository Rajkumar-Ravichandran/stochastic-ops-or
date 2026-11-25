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
