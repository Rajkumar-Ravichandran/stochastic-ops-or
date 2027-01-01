from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from staffing.cli import main
from staffing.shift_optimize import (
    solve_chance_constrained_shift_staffing,
    solve_shift_staffing,
)


def test_shift_optimizer_covers_hourly_requirements_and_minimizes_paid_hours() -> None:
    demand = pd.DataFrame(
        {
            "day": [0, 0, 0, 0],
            "hour": [8, 9, 10, 11],
            "expected_volume": [12.5, 25.0, 12.5, 0.0],
        }
    )

    schedule, meta = solve_shift_staffing(demand, shift_lengths=(2,))

    assert meta["status"] == "OPTIMAL"
    assert meta["optimality_proven"] is True
    assert schedule["required_agents"].tolist() == [1, 2, 1, 0]
    assert (schedule["agents"] >= schedule["required_agents"]).all()
    assert schedule["shortfall_plan"].tolist() == [0, 0, 0, 0]
    assert meta["agent_hours"] == 4
    assert meta["shift_count"] == 2
    assert all(shift["start_hour"] in range(8, 12) for shift in meta["shifts"])
    assert meta["solver_wall_time_seconds"] >= 0
    assert meta["composite_objective_gap"] == 0
    assert meta["composite_relative_gap"] == 0
    assert meta["composite_objective_value"] == meta["composite_best_objective_bound"]
    assert meta["composite_objective_gap"] == pytest.approx(
        max(0, meta["composite_objective_value"] - meta["composite_best_objective_bound"])
    )


def test_shift_optimizer_reports_gap_for_feasible_solution_without_proof(monkeypatch) -> None:
    from ortools.sat.python import cp_model

    real_solver_type = cp_model.CpSolver

    class FeasibleSolver:
        def __init__(self) -> None:
            self._solver = real_solver_type()
            self.parameters = self._solver.parameters

        def solve(self, model):
            self._solver.solve(model)
            self.wall_time = self._solver.wall_time
            return cp_model.FEASIBLE

        @property
        def objective_value(self):
            return self._solver.objective_value

        @property
        def best_objective_bound(self):
            return max(0.0, self._solver.best_objective_bound - 100.0)

        def status_name(self, status):
            return "FEASIBLE"

        def value(self, variable):
            return self._solver.value(variable)

    monkeypatch.setattr(cp_model, "CpSolver", FeasibleSolver)
    demand = pd.DataFrame({"hour": [8, 9], "expected_volume": [12.5, 0.0]})

    schedule, meta = solve_shift_staffing(demand, shift_lengths=(1,))

    assert meta["status"] == "FEASIBLE"
    assert meta["optimality_proven"] is False
    assert meta["composite_objective_gap"] == pytest.approx(
        meta["composite_objective_value"] - meta["composite_best_objective_bound"]
    )
    assert meta["composite_objective_gap"] > 0
    assert schedule["agents"].tolist() == [1, 0]


def test_shift_optimizer_keeps_day_boundaries() -> None:
    demand = pd.DataFrame(
        {
            "day": [0, 0, 1, 1],
            "hour": [0, 1, 0, 1],
            "expected_volume": [12.5, 0.0, 0.0, 12.5],
        }
    )

    schedule, meta = solve_shift_staffing(demand, shift_lengths=(2,))

    assert schedule["agents"].tolist() == [1, 1, 1, 1]
    assert meta["agent_hours"] == 4
    assert meta["shift_count"] == 2
    assert {shift["day"] for shift in meta["shifts"]} == {0, 1}


def test_shift_optimizer_orders_hours_for_coverage_and_preserves_input_rows() -> None:
    demand = pd.DataFrame(
        {"day": [3, 3], "hour": [9, 8], "expected_volume": [25.0, 12.5]},
        index=[11, 5],
    )

    schedule, meta = solve_shift_staffing(demand, shift_lengths=(2,))

    assert schedule.index.tolist() == [11, 5]
    assert schedule["required_agents"].tolist() == [2, 1]
    assert (schedule["agents"] >= schedule["required_agents"]).all()
    assert meta["agent_hours"] == 4
    assert meta["shifts"][0]["start_hour"] == 8


def test_shift_optimizer_is_repeatable() -> None:
    demand = pd.DataFrame({"hour": [8, 9, 10, 11], "expected_volume": [12.5, 25.0, 12.5, 0.0]})

    first_schedule, first_meta = solve_shift_staffing(demand, shift_lengths=(2, 3))
    second_schedule, second_meta = solve_shift_staffing(demand, shift_lengths=(2, 3))

    pd.testing.assert_series_equal(first_schedule["agents"], second_schedule["agents"])
    assert first_meta["shifts"] == second_meta["shifts"]


def test_shift_optimizer_rejects_infeasible_capacity_cap() -> None:
    demand = pd.DataFrame({"hour": [0, 1], "expected_volume": [1000.0, 0.0]})

    with pytest.raises(RuntimeError, match="did not find a feasible schedule: INFEASIBLE"):
        solve_shift_staffing(demand, shift_lengths=(2,), max_agents_per_start=1)


def test_max_agents_per_start_applies_across_shift_lengths() -> None:
    demand = pd.DataFrame({"hour": [8, 9], "expected_volume": [25.0, 12.5]})

    with pytest.raises(RuntimeError, match="did not find a feasible schedule: INFEASIBLE"):
        solve_shift_staffing(demand, shift_lengths=(1, 2), max_agents_per_start=1)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"shift_lengths": ()}, ValueError, "at least one shift length"),
        ({"shift_lengths": (0,)}, ValueError, "positive integers"),
        ({"shift_lengths": (1.5,)}, TypeError, "contain integers"),
        ({"shift_lengths": (2, 2)}, ValueError, "must not contain duplicates"),
        ({"max_agents_per_start": -1}, ValueError, "non-negative integer"),
        ({"max_time_seconds": 0}, ValueError, "finite positive number"),
    ],
)
def test_shift_optimizer_rejects_invalid_parameters(kwargs, error, message) -> None:
    demand = pd.DataFrame({"hour": [8, 9], "expected_volume": [12.5, 0.0]})

    with pytest.raises(error, match=message):
        solve_shift_staffing(demand, **kwargs)


def test_shift_optimizer_rejects_gapped_hours_and_shifts_longer_than_horizon() -> None:
    with pytest.raises(ValueError, match="unique and consecutive"):
        solve_shift_staffing(
            pd.DataFrame({"hour": [8, 10], "expected_volume": [0.0, 0.0]}),
            shift_lengths=(1,),
        )


def test_chance_constrained_shift_plan_meets_sample_daily_target() -> None:
    demand = pd.DataFrame(
        {
            "day": [0, 0, 0, 0],
            "hour": [8, 9, 10, 11],
            "expected_volume": [10.0, 10.0, 10.0, 10.0],
        }
    )
    scenarios = np.asarray(
        [
            [10, 10, 10, 10],
            [10, 10, 10, 10],
            [10, 25, 10, 10],
            [10, 25, 10, 10],
            [10, 25, 10, 25],
        ]
    )

    schedule, meta = solve_chance_constrained_shift_staffing(
        demand,
        scenarios,
        service_confidence=0.8,
        max_shortage_hours_per_day=1,
        shift_lengths=(1,),
    )

    result = meta["scenario_chance_constraint"]
    assert result["allowed_failure_scenarios_per_day"] == 1
    assert result["training_results_by_day"][0]["failure_scenarios"] == 1
    assert result["training_results_by_day"][0]["compliance_rate"] == 0.8
    assert schedule["agents"].tolist() == [1, 0, 1, 1]


def test_chance_constraint_is_per_day_and_preserves_input_row_order() -> None:
    demand = pd.DataFrame(
        {
            "day": [1, 0, 1, 0],
            "hour": [9, 9, 8, 8],
            "expected_volume": [10.0, 10.0, 10.0, 10.0],
        },
        index=[14, 7, 22, 3],
    )
    scenarios = np.full((4, 4), 10)
    scenarios[0, 0] = 25
    scenarios[1, 1] = 25

    schedule, meta = solve_chance_constrained_shift_staffing(
        demand,
        scenarios,
        service_confidence=1,
        max_shortage_hours_per_day=0,
        shift_lengths=(1,),
    )

    assert schedule.index.tolist() == [14, 7, 22, 3]
    days = meta["scenario_chance_constraint"]["training_results_by_day"]
    assert [day["day"] for day in days] == [1, 0]
    assert all(day["failure_scenarios"] == 0 for day in days)
    day_diagnostics = meta["daily_solver_diagnostics"]
    assert [day["day"] for day in day_diagnostics] == [1, 0]
    assert meta["solver_wall_time_seconds"] == pytest.approx(
        sum(day["solver_wall_time_seconds"] for day in day_diagnostics)
    )


def test_chance_constrained_optimizer_reports_infeasible_capacity() -> None:
    demand = pd.DataFrame({"hour": [8, 9], "expected_volume": [0.0, 0.0]})
    scenarios = np.asarray([[1000, 0], [1000, 0]])

    with pytest.raises(RuntimeError, match="did not find a feasible schedule: INFEASIBLE"):
        solve_chance_constrained_shift_staffing(
            demand,
            scenarios,
            service_confidence=1,
            max_shortage_hours_per_day=0,
            shift_lengths=(1,),
            max_agents_per_start=1,
        )


def test_chance_constrained_optimizer_rejects_staffing_requirement_overflow() -> None:
    demand = pd.DataFrame({"hour": [8, 9], "expected_volume": [0.0, 0.0]})
    scenarios = np.full((2, 2), 1e308)

    with pytest.raises(ValueError, match="supported staffing range"):
        solve_chance_constrained_shift_staffing(
            demand,
            scenarios,
            agents_per_contact=1e308,
        )


@pytest.mark.parametrize(
    ("scenario_demands", "kwargs", "error", "message"),
    [
        (np.ones((1, 2)), {}, ValueError, "at least 2"),
        (np.ones((2, 1)), {}, ValueError, "shape"),
        (np.asarray([[1.5, 2], [2, 2]]), {}, ValueError, "non-negative integers"),
        (np.asarray([[-1, 2], [2, 2]]), {}, ValueError, "non-negative integers"),
        (np.asarray([[np.inf, 2], [2, 2]]), {}, ValueError, "non-negative integers"),
        (np.asarray([[1, 2], [2, 2]]), {"service_confidence": 0}, ValueError, "range"),
        (
            np.asarray([[1, 2], [2, 2]]),
            {"max_shortage_hours_per_day": -1},
            ValueError,
            "non-negative integer",
        ),
        (
            np.asarray([[1, 2], [2, 2]]),
            {"max_shortage_hours_per_day": 3},
            ValueError,
            "fit within every day's horizon",
        ),
    ],
)
def test_chance_constrained_optimizer_rejects_invalid_inputs(
    scenario_demands, kwargs, error, message
) -> None:
    demand = pd.DataFrame({"hour": [8, 9], "expected_volume": [1.0, 1.0]})

    with pytest.raises(error, match=message):
        solve_chance_constrained_shift_staffing(
            demand,
            scenario_demands,
            shift_lengths=(1,),
            **kwargs,
        )
    with pytest.raises(ValueError, match="fit within every day's demand horizon"):
        solve_shift_staffing(
            pd.DataFrame({"hour": [8, 9], "expected_volume": [0.0, 0.0]}),
            shift_lengths=(3,),
        )


def test_shift_mode_is_available_from_cli(capsys, tmp_path) -> None:
    schedule_path = tmp_path / "plans" / "shift.json"
    main(
        [
            "--days",
            "1",
            "--mc",
            "2",
            "--mode",
            "shift",
            "--shift-lengths",
            "4,8",
            "--schedule-out",
            str(schedule_path),
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert report["staffing_mode"] == "shift"
    assert report["optimizer"]["solver"] == "CP-SAT"
    assert report["optimizer"]["agent_hours"] == report["agent_hours"]
    assert report["service_level"]["mean"] >= 0
    assert report["inputs"]["shift_lengths"] == [4, 8]
    assert report["schedule_file"] == str(schedule_path)
    assert "shifts" not in report["optimizer"]
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    assert len(schedule["plans"]["shift"]["hourly_coverage"]) == 24
    assert schedule["plans"]["shift"]["shifts"]


def test_default_cli_keeps_existing_report_fields(capsys) -> None:
    main(["--days", "1", "--mc", "2"])

    report = json.loads(capsys.readouterr().out)
    assert {"optimizer", "service_level_mean", "service_level_p05", "agent_hours"} <= set(report)


def test_compare_mode_uses_paired_monte_carlo_replications(capsys) -> None:
    main(["--days", "1", "--mc", "3", "--mode", "compare", "--shift-lengths", "4,8"])

    report = json.loads(capsys.readouterr().out)
    assert report["staffing_mode"] == "compare"
    assert report["monte_carlo_runs"] == 3
    assert report["inputs"]["seed"] == 0
    assert set(report["agent_hours"]) == {"hourly", "shift"}
    assert set(report["service_level"]) == {"hourly", "shift"}
    difference = report["paired_shift_minus_hourly"]
    assert difference["p05"] <= difference["p95"]
    assert "shifts" not in report["shift_optimizer"]


def test_quantile_shift_mode_reports_disjoint_validation_and_three_plans(capsys, tmp_path) -> None:
    schedule_path = tmp_path / "quantile-plans.json"
    main(
        [
            "--days",
            "1",
            "--seed",
            "9",
            "--mc",
            "8",
            "--planning-mc",
            "100",
            "--coverage-quantile",
            "0.9",
            "--mode",
            "quantile-shift",
            "--shift-lengths",
            "4,8",
            "--schedule-out",
            str(schedule_path),
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert report["staffing_mode"] == "quantile-shift"
    assert report["planning"]["scenarios"] == 100
    assert report["planning"]["coverage_quantile"] == 0.9
    assert report["validation"]["scenarios"] == 8
    assert report["validation"]["planning_validation_draws_disjoint"] is True
    validation_seeds = report["validation"]["seed_ids"]
    assert len(validation_seeds) == 8
    assert len(set(validation_seeds)) == 8
    assert report["planning"]["seed"] != report["inputs"]["demand_seed"]
    assert report["planning"]["seed"] not in validation_seeds
    assert report["inputs"]["demand_seed"] not in validation_seeds
    assert set(report["service_level"]) == {
        "hourly",
        "expected_shift",
        "quantile_shift",
    }
    assert set(report["hourly_demand_coverage_rate"]) == set(report["service_level"])
    assert "mean_ci95_conditional_on_plan" in report["service_level"]["quantile_shift"]
    assert "quantile_minus_expected_shift" in report["paired_service_level_difference"]
    assert report["inputs"]["planning_scenarios"] == 100
    assert report["inputs"]["coverage_quantile"] == 0.9

    plans = json.loads(schedule_path.read_text(encoding="utf-8"))["plans"]
    assert set(plans) == {"hourly", "expected_shift", "quantile_shift"}
    quantile_rows = plans["quantile_shift"]["hourly_coverage"]
    assert len(quantile_rows) == 24
    assert all("coverage_target_volume" in row for row in quantile_rows)
    assert all("expected_volume" in row for row in quantile_rows)


def test_quantile_shift_rejects_one_validation_replication() -> None:
    with pytest.raises(SystemExit) as error:
        main(["--mode", "quantile-shift", "--mc", "1"])
    assert error.value.code == 2


def test_scenario_shift_cli_reports_independent_validation_and_schedule(capsys, tmp_path) -> None:
    schedule_path = tmp_path / "scenario-plan.json"
    main(
        [
            "--days",
            "2",
            "--seed",
            "5",
            "--mc",
            "5",
            "--planning-mc",
            "10",
            "--service-confidence",
            "0.8",
            "--max-shortage-hours-per-day",
            "1",
            "--daily-intensity-cv",
            "0.35",
            "--validation-daily-intensity-cv",
            "0.0",
            "--mode",
            "scenario-shift",
            "--shift-lengths",
            "1",
            "--schedule-out",
            str(schedule_path),
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert report["staffing_mode"] == "scenario-shift"
    assert report["planning"]["scenarios"] == 10
    assert report["planning"]["demand_model"] == "Gamma-Poisson counts with shared daily intensity"
    assert report["planning"]["daily_intensity_cv"] == 0.35
    assert report["validation"]["daily_intensity_cv"] == 0.0
    assert report["validation"]["demand_model"] == "independent Poisson counts by hour"
    assert report["validation"]["demand_model_matches_planning"] is False
    assert (
        "includes model shift"
        in report["validation"]["training_validation_difference_interpretation"]
    )
    assert report["validation"]["validation_draws_paired_across_cv_values"] is False
    assert report["validation"]["plans_fit_once_for_all_cv_values"] is True
    assert len(report["validation"]["sensitivity"]) == 1
    assert (
        "paired_service_level_difference_from_primary" not in report["validation"]["sensitivity"][0]
    )
    assert report["planning"]["constraint_scope"] == "per day, on the finite planning sample"
    assert report["planning"]["out_of_sample_guarantee"] is False
    assert report["validation"]["scenarios"] == 5
    assert report["validation"]["planning_validation_draws_disjoint"] is True
    assert report["validation"]["daily_capacity_compliance"]["scenario_shift"]["trials"] == 10
    scenario_days = report["validation"]["daily_capacity_compliance_by_day"]["scenario_shift"]
    assert [entry["day"] for entry in scenario_days] == [0, 1]
    assert all(entry["trials"] == 5 for entry in scenario_days)
    assert all("wilson_95" in entry for entry in scenario_days)
    assert all("training_compliance_rate" in entry for entry in scenario_days)
    assert all("validation_minus_training_percentage_points" in entry for entry in scenario_days)
    assert all(
        entry["validation_minus_training_percentage_points"]
        == round((entry["passes"] / entry["trials"] - entry["training_compliance_rate"]) * 100, 2)
        for entry in scenario_days
    )
    pooled = report["validation"]["daily_capacity_compliance"]["scenario_shift"]
    assert sum(entry["passes"] for entry in scenario_days) == pooled["passes"]
    assert sum(entry["trials"] for entry in scenario_days) == pooled["trials"]
    assert report["optimizers"]["scenario_shift"]["scenario_chance_constraint"]
    scenario_optimizer = report["optimizers"]["scenario_shift"]
    assert scenario_optimizer["solver_wall_time_seconds"] >= 0
    assert len(scenario_optimizer["daily_solver_diagnostics"]) == 2
    day_diagnostic = scenario_optimizer["daily_solver_diagnostics"][0]
    assert day_diagnostic["composite_objective_gap"] >= 0
    assert 0 <= day_diagnostic["composite_relative_gap"] <= 1
    plans = json.loads(schedule_path.read_text(encoding="utf-8"))["plans"]
    assert set(plans) == {"hourly", "expected_shift", "scenario_shift"}


def test_validation_cv_override_does_not_change_planning_or_schedule(capsys, tmp_path) -> None:
    common = [
        "--days",
        "2",
        "--seed",
        "31",
        "--mc",
        "6",
        "--planning-mc",
        "12",
        "--daily-intensity-cv",
        "0.35",
        "--mode",
        "scenario-shift",
        "--shift-lengths",
        "1",
    ]
    reports = []
    schedules = []
    for validation_cv in ("0.0", "0.7", "0.7"):
        schedule_path = tmp_path / f"scenario-plan-{len(reports)}.json"
        main(
            [
                *common,
                "--validation-daily-intensity-cv",
                validation_cv,
                "--schedule-out",
                str(schedule_path),
            ]
        )
        reports.append(json.loads(capsys.readouterr().out))
        schedules.append(json.loads(schedule_path.read_text(encoding="utf-8")))

    assert reports[0]["planning"] == reports[1]["planning"]
    assert (
        reports[0]["optimizers"]["scenario_shift"]["scenario_chance_constraint"]
        == (reports[1]["optimizers"]["scenario_shift"]["scenario_chance_constraint"])
    )
    assert schedules[0]["plans"] == schedules[1]["plans"]
    assert reports[1]["validation"] == reports[2]["validation"]
    assert reports[1]["service_level"] == reports[2]["service_level"]


def test_validation_cv_grid_reuses_one_fit_and_reports_each_distribution(capsys) -> None:
    main(
        [
            "--days",
            "2",
            "--seed",
            "41",
            "--mc",
            "6",
            "--planning-mc",
            "12",
            "--daily-intensity-cv",
            "0.35",
            "--validation-daily-intensity-cv",
            "0.0",
            "--validation-daily-intensity-cv",
            "0.35",
            "--validation-daily-intensity-cv",
            "0.7",
            "--mode",
            "scenario-shift",
            "--shift-lengths",
            "1",
        ]
    )

    report = json.loads(capsys.readouterr().out)
    validation = report["validation"]
    assert validation["plans_fit_once_for_all_cv_values"] is True
    assert validation["validation_draws_paired_across_cv_values"] is True
    assert len(validation["seed_ids"]) == 6
    assert validation["planning_validation_draws_disjoint"] is True
    assert "paired bootstrap" in validation["cross_cv_difference_inference"]
    assert validation["primary_daily_intensity_cv"] == 0.0
    assert [entry["daily_intensity_cv"] for entry in validation["sensitivity"]] == [
        0.0,
        0.35,
        0.7,
    ]
    assert [entry["demand_model_matches_planning"] for entry in validation["sensitivity"]] == [
        False,
        True,
        False,
    ]
    for entry in validation["sensitivity"]:
        assert entry["daily_capacity_compliance"]["scenario_shift"]["trials"] == 12
        assert entry["daily_capacity_compliance_by_day"]["scenario_shift"]
        assert all(
            result["trials"] == 6
            for result in entry["daily_capacity_compliance_by_day"]["scenario_shift"]
        )
        assert "service_level" in entry
        paired = entry["paired_service_level_difference_from_primary"]
        assert paired["random_paths_paired"] is True
        assert set(paired["plans"]) == {"hourly", "expected_shift", "scenario_shift"}
        assert "mean_ci95_conditional_on_plan" in paired["plans"]["scenario_shift"]
    assert report["service_level"] == validation["sensitivity"][0]["service_level"]
    assert (
        validation["daily_capacity_compliance"]
        == (validation["sensitivity"][0]["daily_capacity_compliance"])
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--mode", "scenario-shift", "--mc", "1"], "at least 2"),
        (["--mode", "scenario-shift", "--service-confidence", "0"], "service-confidence"),
        (["--mode", "scenario-shift", "--daily-intensity-cv", "-0.1"], "daily-intensity-cv"),
        (
            ["--mode", "scenario-shift", "--validation-daily-intensity-cv", "nan"],
            "validation-daily-intensity-cv",
        ),
        (
            ["--mode", "scenario-shift", "--validation-daily-intensity-cv", "-0.1"],
            "validation-daily-intensity-cv",
        ),
        (
            ["--mode", "scenario-shift", "--validation-daily-intensity-cv", "1e200"],
            "validation-daily-intensity-cv",
        ),
        (
            [
                "--mode",
                "scenario-shift",
                "--validation-daily-intensity-cv",
                "0.2",
                "--validation-daily-intensity-cv",
                "0.2",
            ],
            "values must be unique",
        ),
        (
            ["--mode", "compare", "--validation-daily-intensity-cv", "0.35"],
            "only be used",
        ),
        (["--mode", "compare", "--daily-intensity-cv", "0.35"], "only be used"),
        (
            ["--mode", "scenario-shift", "--max-shortage-hours-per-day", "-1"],
            "max-shortage-hours-per-day",
        ),
    ],
)
def test_scenario_shift_cli_rejects_invalid_inputs(arguments, message) -> None:
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2


def test_checked_in_shift_comparison_report_is_reproducible_except_runtime(capsys) -> None:
    expected = json.loads(
        (Path(__file__).parents[1] / "reports" / "shift-comparison-seed0-200.json").read_text(
            encoding="utf-8"
        )
    )

    main(
        [
            "--days",
            "14",
            "--seed",
            "0",
            "--mc",
            "200",
            "--mode",
            "compare",
            "--shift-lengths",
            "4,6,8",
        ]
    )

    actual = json.loads(capsys.readouterr().out)
    _remove_nondeterministic_solver_times(actual)
    _remove_nondeterministic_solver_times(expected)
    assert actual == expected


def test_checked_in_quantile_report_is_reproducible_except_runtime(capsys) -> None:
    expected = json.loads(
        (Path(__file__).parents[1] / "reports" / "quantile-shift-seed0-200.json").read_text(
            encoding="utf-8"
        )
    )

    main(
        [
            "--days",
            "14",
            "--seed",
            "0",
            "--planning-mc",
            "1000",
            "--coverage-quantile",
            "0.95",
            "--mc",
            "200",
            "--mode",
            "quantile-shift",
            "--shift-lengths",
            "4,6,8",
        ]
    )

    actual = json.loads(capsys.readouterr().out)
    _remove_nondeterministic_solver_times(actual)
    _remove_nondeterministic_solver_times(expected)
    assert actual == expected


def _remove_nondeterministic_solver_times(value) -> None:
    if isinstance(value, dict):
        value.pop("solver_wall_time_seconds", None)
        for nested in value.values():
            _remove_nondeterministic_solver_times(nested)
    elif isinstance(value, list):
        for nested in value:
            _remove_nondeterministic_solver_times(nested)


def test_cli_rejects_invalid_shift_lengths() -> None:
    with pytest.raises(SystemExit) as error:
        main(["--mode", "shift", "--shift-lengths", "4,bad"])
    assert error.value.code == 2
