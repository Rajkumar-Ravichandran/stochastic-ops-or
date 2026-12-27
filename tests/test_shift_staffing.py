from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from staffing.cli import main
from staffing.shift_optimize import solve_shift_staffing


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


def test_checked_in_shift_comparison_report_is_reproducible(capsys) -> None:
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

    assert json.loads(capsys.readouterr().out) == expected


def test_checked_in_quantile_report_is_reproducible(capsys) -> None:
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

    assert json.loads(capsys.readouterr().out) == expected


def test_cli_rejects_invalid_shift_lengths() -> None:
    with pytest.raises(SystemExit) as error:
        main(["--mode", "shift", "--shift-lengths", "4,bad"])
    assert error.value.code == 2
