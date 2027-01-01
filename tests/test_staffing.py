import numpy as np
import pandas as pd
import pulp
import pytest
from scipy.stats import gamma, poisson

from staffing.demand import (
    estimate_hourly_demand_quantile,
    generate_hourly_demand,
    sample_hourly_demand_scenarios,
    sample_paired_hourly_demand_scenarios,
    simulate_realized,
)
from staffing.optimize import simulate_service_level, solve_staffing


def test_optimizer_feasible() -> None:
    d = generate_hourly_demand(3, seed=1)
    sched, meta = solve_staffing(d, max_agents=100)
    assert meta["status"] == "Optimal"
    assert sched["agents"].max() > 0


def test_optimizer_does_not_return_schedule_without_optimal_solution(monkeypatch) -> None:
    def report_infeasible(problem, solver=None):
        problem.status = pulp.LpStatusInfeasible

    monkeypatch.setattr(pulp.LpProblem, "solve", report_infeasible)

    with pytest.raises(RuntimeError, match="did not find an optimal schedule: Infeasible"):
        solve_staffing(pd.DataFrame({"expected_volume": [10.0]}))


def test_mc_service_level_in_range() -> None:
    d = generate_hourly_demand(7, seed=2)
    sched, _ = solve_staffing(d, max_agents=80)
    r = simulate_realized(d, seed=3)
    sl = simulate_service_level(sched, r)
    assert 0.0 <= sl["service_level"] <= 1.0


def test_default_realized_demand_keeps_independent_poisson_draw_sequence() -> None:
    demand = pd.DataFrame({"expected_volume": [10.0, 20.0, 30.0]})
    expected = np.random.default_rng(17).poisson(demand["expected_volume"].to_numpy())

    actual = simulate_realized(demand, seed=17)

    np.testing.assert_array_equal(actual["realized_volume"].to_numpy(), expected)


def test_paired_cv_sampler_uses_the_same_inverse_cdf_draws() -> None:
    demand = pd.DataFrame(
        {"day": [1, 0, 1], "expected_volume": [12.0, 8.0, 24.0]},
        index=[5, 2, 9],
    )
    scenario_seeds = list(range(71, 103))
    actual = sample_paired_hourly_demand_scenarios(
        demand, scenario_seeds=scenario_seeds, daily_intensity_cvs=[0.0, 0.4]
    )
    repeated = sample_paired_hourly_demand_scenarios(
        demand, scenario_seeds=scenario_seeds, daily_intensity_cvs=[0.0, 0.4]
    )
    assert actual.keys() == repeated.keys()
    for cv in actual:
        np.testing.assert_array_equal(actual[cv], repeated[cv])
        assert actual[cv].shape == (len(scenario_seeds), len(demand))
        assert np.issubdtype(actual[cv].dtype, np.integer)

    intensity_uniforms = np.empty((len(scenario_seeds), 2))
    count_uniforms = np.empty((len(scenario_seeds), len(demand)))
    for index, scenario_seed in enumerate(scenario_seeds):
        rng = np.random.default_rng(scenario_seed)
        intensity_uniforms[index] = rng.random(2)
        count_uniforms[index] = rng.random(len(demand))
    intensity_uniforms = np.maximum(intensity_uniforms, np.nextafter(0.0, 1.0))
    day_by_position = np.asarray([0, 1, 0])
    shape, scale = 1 / 0.4**2, 0.4**2
    multipliers = gamma.ppf(intensity_uniforms, a=shape, scale=scale)
    expected = poisson.ppf(
        count_uniforms,
        mu=demand["expected_volume"].to_numpy()[None, :] * multipliers[:, day_by_position],
    ).astype(np.int64)
    np.testing.assert_array_equal(actual[0.4], expected)


def test_paired_cv_sampler_preserves_gamma_poisson_day_correlation() -> None:
    demand = pd.DataFrame({"day": [0, 0], "expected_volume": [10.0, 20.0]})
    seed_sequences = np.random.SeedSequence(31).spawn(20_000)
    scenario_seeds = [
        int(sequence.generate_state(1, dtype=np.uint64)[0]) for sequence in seed_sequences
    ]
    samples = sample_paired_hourly_demand_scenarios(
        demand, scenario_seeds=scenario_seeds, daily_intensity_cvs=[0.0, 0.5]
    )[0.5]
    covariance = float(np.cov(samples[:, 0], samples[:, 1], ddof=0)[0, 1])
    assert covariance == pytest.approx(50.0, abs=4.5)


def test_paired_cv_sampler_rejects_duplicate_coefficients_and_boolean_cv() -> None:
    demand = pd.DataFrame({"expected_volume": [10.0]})
    with pytest.raises(ValueError, match="must not contain duplicates"):
        sample_paired_hourly_demand_scenarios(
            demand, scenario_seeds=[1, 2], daily_intensity_cvs=[0.35, 0.35]
        )
    with pytest.raises(TypeError, match="daily_intensity_cv must be a number"):
        sample_paired_hourly_demand_scenarios(
            demand, scenario_seeds=[1, 2], daily_intensity_cvs=[True]
        )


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


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), "bad"])
def test_optimizer_rejects_invalid_expected_volume(value) -> None:
    with pytest.raises(
        ValueError, match="expected_volume must contain finite non-negative numbers"
    ):
        solve_staffing(pd.DataFrame({"expected_volume": [value]}))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"agents_per_contact": 0}, "agents_per_contact must be a finite positive number"),
        ({"agents_per_contact": np.nan}, "agents_per_contact must be a finite positive number"),
        (
            {"agents_per_contact": 1e-320},
            "agents_per_contact is too small to produce finite capacity",
        ),
        ({"max_agents": -1}, "max_agents must be a non-negative integer"),
        ({"max_agents": 1.5}, "max_agents must be a non-negative integer"),
        ({"backlog_cost": np.inf}, "backlog_cost must be a finite non-negative number"),
    ],
)
def test_optimizer_rejects_invalid_parameters(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        solve_staffing(pd.DataFrame({"expected_volume": [10]}), **parameters)


def test_optimizer_rejects_missing_or_empty_demand() -> None:
    with pytest.raises(ValueError, match="expected_volume"):
        solve_staffing(pd.DataFrame({"volume": [10]}))
    with pytest.raises(ValueError, match="at least one row"):
        solve_staffing(pd.DataFrame({"expected_volume": []}))


@pytest.mark.parametrize("value", [0, float("nan"), float("inf")])
def test_service_simulation_rejects_invalid_capacity_ratio(value) -> None:
    frame = pd.DataFrame({"agents": [1], "realized_volume": [10]})

    with pytest.raises(ValueError, match="agents_per_contact must be a finite positive number"):
        simulate_service_level(frame, frame, agents_per_contact=value)


def test_service_simulation_rejects_capacity_ratio_with_infinite_reciprocal() -> None:
    frame = pd.DataFrame({"agents": [1], "realized_volume": [10]})

    with pytest.raises(
        ValueError, match="agents_per_contact is too small to produce finite capacity"
    ):
        simulate_service_level(frame, frame, agents_per_contact=1e-320)


def test_service_simulation_rejects_misaligned_rows() -> None:
    schedule = pd.DataFrame({"agents": [1]}, index=[1])
    realized = pd.DataFrame({"realized_volume": [10]}, index=[2])

    with pytest.raises(ValueError, match="matching indexes"):
        simulate_service_level(schedule, realized)


def test_service_simulation_rejects_misaligned_hours_after_index_reset() -> None:
    schedule = pd.DataFrame({"day": [0, 0], "hour": [8, 9], "agents": [1, 0]})
    realized = pd.DataFrame({"day": [0, 0], "hour": [9, 8], "realized_volume": [100, 1]})

    with pytest.raises(ValueError, match="matching day/hour values"):
        simulate_service_level(schedule, realized)


@pytest.mark.parametrize("value", [-1, 1.5, np.nan, np.inf, "bad"])
def test_service_simulation_rejects_invalid_agent_counts(value) -> None:
    schedule = pd.DataFrame({"agents": [value]})
    realized = pd.DataFrame({"realized_volume": [10]})

    with pytest.raises(ValueError, match="agents must contain finite non-negative integers"):
        simulate_service_level(schedule, realized)


def test_service_level_is_weighted_by_realized_contacts_and_ignores_empty_hours() -> None:
    schedule = pd.DataFrame({"agents": [0, 1, 0]})
    realized = pd.DataFrame({"realized_volume": [100, 1, 0]})

    result = simulate_service_level(schedule, realized)

    assert result["service_level"] == pytest.approx(1 / 101)
    assert result["total_shortfall"] == 100
    assert result["total_agents_hours"] == 1


def test_service_level_is_one_when_there_is_no_realized_demand() -> None:
    schedule = pd.DataFrame({"agents": ["1", "2"]})
    realized = pd.DataFrame({"realized_volume": [0, 0]})

    result = simulate_service_level(schedule, realized)

    assert result["service_level"] == 1.0
    assert result["total_agents_hours"] == 3


@pytest.mark.parametrize("days", [0, -1, 1.5, True])
def test_demand_generator_rejects_invalid_day_count(days) -> None:
    with pytest.raises(ValueError, match="days must be a positive integer"):
        generate_hourly_demand(days=days)


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_demand_generator_rejects_invalid_seed(seed) -> None:
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        generate_hourly_demand(seed=seed)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, "bad"])
def test_realized_demand_rejects_invalid_expected_volume(value) -> None:
    with pytest.raises(
        ValueError, match="expected_volume must contain finite non-negative numbers"
    ):
        simulate_realized(pd.DataFrame({"expected_volume": [value]}), seed=4)


def test_realized_demand_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="demand must include at least one row"):
        simulate_realized(pd.DataFrame({"expected_volume": []}))


def test_hourly_demand_quantile_is_repeatable_and_preserves_row_order() -> None:
    demand = pd.DataFrame({"hour": [9, 8], "expected_volume": [30.0, 10.0]}, index=[4, 2])

    first = estimate_hourly_demand_quantile(demand, planning_scenarios=1000, quantile=0.95, seed=17)
    second = estimate_hourly_demand_quantile(
        demand, planning_scenarios=1000, quantile=0.95, seed=17
    )

    np.testing.assert_array_equal(first, second)
    assert first.shape == (2,)
    assert first.dtype == np.int64
    assert first[0] > first[1]


def test_hourly_scenarios_are_repeatable_and_follow_input_order() -> None:
    demand = pd.DataFrame({"expected_volume": [30.0, 10.0]}, index=[9, 2])

    first = sample_hourly_demand_scenarios(demand, scenarios=50, seed=31)
    second = sample_hourly_demand_scenarios(demand, scenarios=50, seed=31)

    assert first.shape == (50, 2)
    assert np.issubdtype(first.dtype, np.integer)
    np.testing.assert_array_equal(first, second)


def test_shared_daily_intensity_preserves_means_and_adds_within_day_correlation() -> None:
    demand = pd.DataFrame(
        {
            "day": [0, 0, 1],
            "hour": [8, 9, 8],
            "expected_volume": [25.0, 25.0, 25.0],
        }
    )
    first = sample_hourly_demand_scenarios(
        demand, scenarios=40_000, seed=19, daily_intensity_cv=0.4
    )
    second = sample_hourly_demand_scenarios(
        demand, scenarios=40_000, seed=19, daily_intensity_cv=0.4
    )

    np.testing.assert_array_equal(first, second)
    assert first.mean(axis=0) == pytest.approx([25, 25, 25], abs=0.35)
    assert first[:, 0].var() == pytest.approx(125, abs=5)
    same_day_correlation = np.corrcoef(first[:, 0], first[:, 1])[0, 1]
    cross_day_correlation = np.corrcoef(first[:, 0], first[:, 2])[0, 1]
    assert same_day_correlation > 0.7
    assert abs(cross_day_correlation) < 0.03


@pytest.mark.parametrize("daily_intensity_cv", [-0.1, np.nan, np.inf, True, "0.2", 1e200])
def test_hourly_scenario_sampler_rejects_invalid_daily_intensity_cv(daily_intensity_cv) -> None:
    error = (
        TypeError
        if isinstance(daily_intensity_cv, str) or daily_intensity_cv is True
        else ValueError
    )
    with pytest.raises(error, match="daily_intensity_cv"):
        sample_hourly_demand_scenarios(
            pd.DataFrame({"day": [0], "expected_volume": [10.0]}),
            scenarios=5,
            daily_intensity_cv=daily_intensity_cv,
        )


@pytest.mark.parametrize(
    ("scenarios", "seed", "message"),
    [(0, 0, "positive integer"), (True, 0, "positive integer"), (4, -1, "non-negative integer")],
)
def test_hourly_scenario_sampler_rejects_invalid_controls(scenarios, seed, message) -> None:
    demand = pd.DataFrame({"expected_volume": [10.0]})

    with pytest.raises(ValueError, match=message):
        sample_hourly_demand_scenarios(demand, scenarios=scenarios, seed=seed)


def test_hourly_demand_quantile_is_monotone_and_zero_stays_zero() -> None:
    demand = pd.DataFrame({"expected_volume": [0.0, 10.0]})

    low = estimate_hourly_demand_quantile(demand, planning_scenarios=500, quantile=0.5, seed=3)
    high = estimate_hourly_demand_quantile(demand, planning_scenarios=500, quantile=0.95, seed=3)

    assert low[0] == high[0] == 0
    assert (high >= low).all()


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, "bad"])
def test_hourly_demand_quantile_rejects_invalid_expected_volume(value) -> None:
    with pytest.raises(
        ValueError, match="expected_volume must contain finite non-negative numbers"
    ):
        estimate_hourly_demand_quantile(
            pd.DataFrame({"expected_volume": [value]}),
            planning_scenarios=10,
            quantile=0.95,
        )


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"planning_scenarios": 0, "quantile": 0.95}, ValueError, "positive integer"),
        ({"planning_scenarios": True, "quantile": 0.95}, ValueError, "positive integer"),
        ({"planning_scenarios": 10, "quantile": 0}, ValueError, "range"),
        ({"planning_scenarios": 10, "quantile": np.inf}, ValueError, "finite"),
        ({"planning_scenarios": 10, "quantile": "0.95"}, TypeError, "must be a number"),
        (
            {"planning_scenarios": 10, "quantile": 0.95, "seed": -1},
            ValueError,
            "non-negative integer",
        ),
    ],
)
def test_hourly_demand_quantile_rejects_invalid_parameters(kwargs, error, message) -> None:
    with pytest.raises(error, match=message):
        estimate_hourly_demand_quantile(pd.DataFrame({"expected_volume": [10.0]}), **kwargs)


def test_cli_rejects_zero_monte_carlo_runs() -> None:
    from staffing.cli import main

    with pytest.raises(SystemExit) as error:
        main(["--mc", "0"])
    assert error.value.code == 2


def test_cli_percentile_interpolates_the_requested_tail() -> None:
    from staffing.cli import _percentile

    assert _percentile([0.0, 10.0, 20.0], 5) == pytest.approx(1.0)
    assert _percentile([7.0], 5) == 7.0
