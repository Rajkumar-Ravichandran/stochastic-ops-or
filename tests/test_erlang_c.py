import itertools
import json
import math

import pytest

from staffing.cli import main
from staffing.erlang_c import (
    erlang_c_metrics,
    erlang_c_sensitivity,
    minimum_agents_for_service_level,
)


def test_mm1_matches_closed_form_delay_and_zero_threshold_service_level():
    result = erlang_c_metrics(
        calls_per_interval=10,
        interval_seconds=60,
        aht_seconds=3,
        agents=1,
        target_wait_seconds=0,
    )

    assert result["offered_load_erlangs"] == pytest.approx(0.5)
    assert result["occupancy"] == pytest.approx(0.5)
    assert result["probability_of_wait"] == pytest.approx(0.5)
    assert result["service_level"] == pytest.approx(0.5)


def test_mm2_matches_closed_form_wait_probability_and_service_level():
    result = erlang_c_metrics(
        calls_per_interval=10,
        interval_seconds=60,
        aht_seconds=6,
        agents=2,
        target_wait_seconds=6,
    )

    assert result["offered_load_erlangs"] == pytest.approx(1.0)
    assert result["probability_of_wait"] == pytest.approx(1 / 3)
    assert result["service_level"] == pytest.approx(1 - math.exp(-1) / 3)


def test_zero_wait_threshold_avoids_nan_for_tiny_handle_time():
    result = erlang_c_metrics(1, 1, 5e-324, 2, 0)

    assert result["probability_of_wait"] == 0.0
    assert result["service_level"] == 1.0


def test_service_level_increases_with_staffing():
    results = [
        erlang_c_metrics(100, 1800, 180, agents, 20)["service_level"] for agents in range(12, 20)
    ]

    assert all(left < right for left, right in itertools.pairwise(results))


def test_minimum_staffing_meets_both_targets_and_is_minimal():
    inputs = (100, 1800, 180, 20, 0.80)
    result = minimum_agents_for_service_level(*inputs, max_occupancy=0.85, max_agents=100)

    assert result["service_level"] >= 0.80
    assert result["occupancy"] <= 0.85
    previous_agents = int(result["agents"]) - 1
    if previous_agents <= result["offered_load_erlangs"]:
        assert previous_agents <= result["offered_load_erlangs"]
    else:
        previous = erlang_c_metrics(100, 1800, 180, previous_agents, 20)
        assert previous["service_level"] < 0.80 or previous["occupancy"] > 0.85


def test_zero_load_needs_no_agents_and_has_no_queue():
    result = minimum_agents_for_service_level(0, 1800, 180, 20, 0.95)

    assert result == {
        "agents": 0,
        "offered_load_erlangs": 0.0,
        "occupancy": 0.0,
        "probability_of_wait": 0.0,
        "service_level": 1.0,
    }


def test_erlang_b_recursion_stays_finite_for_large_load():
    result = erlang_c_metrics(250_000, 1800, 180, 30_000, 20)

    assert 0 <= result["probability_of_wait"] <= 1
    assert 0 <= result["service_level"] <= 1
    assert result["occupancy"] < 1


def test_offered_load_avoids_intermediate_overflow_and_underflow():
    with pytest.raises(ValueError, match="agents must exceed offered load"):
        erlang_c_metrics(1e308, 1e308, 1e308, 100, 20)

    result = erlang_c_metrics(1e-308, 1e-308, 1e-308, 1, 0)
    assert result["offered_load_erlangs"] == pytest.approx(1e-308)


def test_wait_exponent_avoids_intermediate_overflow():
    result = erlang_c_metrics(1, 1e308, 1e308, 11, 1e307)

    assert result["service_level"] == pytest.approx(1.0, abs=1e-8)


def test_wait_exponent_avoids_overflow_before_small_threshold_scaling():
    result = erlang_c_metrics(1e308, 1, 1e-308, 11, 1e-308)

    expected = 1 - result["probability_of_wait"] * math.exp(-10)
    assert result["service_level"] == pytest.approx(expected, abs=1e-15)


def test_tiny_occupancy_cap_reports_infeasible_limit_without_overflow():
    with pytest.raises(ValueError, match="no staffing level up to max_agents=500"):
        minimum_agents_for_service_level(1, 1, 1, 1, 0.8, max_occupancy=5e-324)


def test_sensitivity_identity_matches_baseline_and_has_explicit_scope():
    result = erlang_c_sensitivity(
        100, 1800, 180, 20, 0.80, volume_multipliers=(1.0,), aht_multipliers=(1.0,)
    )

    scenario = result["scenarios"][0]
    assert scenario["feasible"] is True
    assert scenario["agent_change"] == 0
    assert scenario["staffing"] == result["baseline"]
    assert "no assigned probabilities" in result["scenario_basis"]


def test_sensitivity_grid_is_ordered_and_staffing_does_not_fall_as_load_rises():
    result = erlang_c_sensitivity(100, 1800, 180, 20, 0.80)
    scenarios = result["scenarios"]

    assert len(scenarios) == 9
    assert [(row["volume_multiplier"], row["aht_multiplier"]) for row in scenarios] == [
        (volume, aht) for volume in (0.9, 1.0, 1.1) for aht in (0.9, 1.0, 1.1)
    ]
    for volume_group in (scenarios[:3], scenarios[3:6], scenarios[6:9]):
        assert all(row["feasible"] for row in volume_group)
        agents = [row["staffing"]["agents"] for row in volume_group]
        assert agents == sorted(agents)
    for index in range(3):
        agents = [scenarios[index + offset]["staffing"]["agents"] for offset in (0, 3, 6)]
        assert agents == sorted(agents)
    for row in scenarios:
        staffing = row["staffing"]
        assert staffing["service_level"] >= 0.80
        assert staffing["occupancy"] <= 0.85
        assert row["agent_change"] == staffing["agents"] - result["baseline"]["agents"]


def test_sensitivity_keeps_infeasible_scenarios_and_reports_capacity_metrics():
    result = erlang_c_sensitivity(
        100,
        1800,
        180,
        20,
        0.80,
        volume_multipliers=(1.0, 1.1),
        aht_multipliers=(1.0, 1.1),
        max_agents=14,
    )

    high_high = result["scenarios"][-1]
    assert high_high["feasible"] is False
    assert high_high["staffing"] is None
    assert high_high["agent_change"] is None
    assert high_high["staffing_at_max_agents"]["agents"] == 14
    assert high_high["staffing_at_max_agents"]["service_level"] < 0.80
    json.dumps(result, allow_nan=False)


def test_sensitivity_marks_scenarios_unstable_at_the_agent_cap():
    result = erlang_c_sensitivity(
        100,
        1800,
        180,
        20,
        0.80,
        volume_multipliers=(1.0, 20.0),
        aht_multipliers=(1.0,),
        max_agents=20,
    )

    high_volume = result["scenarios"][-1]
    assert high_volume["feasible"] is False
    assert high_volume["staffing_at_max_agents"] is None
    assert high_volume["reason"].startswith("no staffing level up to max_agents=20")


def test_sensitivity_evaluates_lower_load_cases_when_baseline_exceeds_agent_cap():
    result = erlang_c_sensitivity(
        100,
        1800,
        180,
        20,
        0.80,
        volume_multipliers=(0.1, 1.0),
        aht_multipliers=(1.0,),
        max_agents=5,
    )

    assert result["baseline_feasible"] is False
    assert result["baseline"] is None
    assert result["scenarios"][0]["feasible"] is True
    assert result["scenarios"][0]["agent_change"] is None
    assert result["scenarios"][1]["feasible"] is False


def test_sensitivity_reports_unattainable_full_service_target_per_scenario():
    result = erlang_c_sensitivity(10, 60, 3, 20, 1.0)

    assert result["baseline_status"] == "infeasible"
    assert (
        result["baseline_reason"] == "target_service_level of 1 is unattainable for positive load"
    )
    assert all(row["status"] == "infeasible" for row in result["scenarios"])


def test_sensitivity_marks_underflowed_positive_input_unrepresentable():
    result = erlang_c_sensitivity(
        1,
        1,
        1e-300,
        20,
        0.80,
        volume_multipliers=(1.0,),
        aht_multipliers=(5e-324,),
    )

    scenario = result["scenarios"][0]
    assert scenario["status"] == "unrepresentable"
    assert scenario["feasible"] is None
    assert scenario["aht_seconds"] is None


def test_sensitivity_reports_unrepresentable_scaled_inputs_without_aborting_grid():
    result = erlang_c_sensitivity(
        1e308,
        1e308,
        1,
        20,
        0.80,
        volume_multipliers=(1.0, 2.0),
        aht_multipliers=(1.0,),
    )

    baseline, overflow = result["scenarios"]
    assert baseline["status"] == "feasible"
    assert overflow["status"] == "unrepresentable"
    assert overflow["feasible"] is None
    assert overflow["calls_per_interval"] is None
    assert "not evaluated" in overflow["reason"]
    json.dumps(result, allow_nan=False)


def test_sensitivity_keeps_grid_when_offered_load_is_unrepresentable():
    result = erlang_c_sensitivity(
        1e-16,
        5e-324,
        1e-16,
        0,
        0.80,
        volume_multipliers=(1.0, 1e308),
        aht_multipliers=(1.0, 1e308),
    )

    assert result["baseline_status"] == "infeasible"
    assert result["scenarios"][0]["status"] == "infeasible"
    assert any(row["status"] == "unrepresentable" for row in result["scenarios"])
    json.dumps(result, allow_nan=False)


def test_sensitivity_can_find_feasible_cases_when_baseline_load_is_unrepresentable():
    result = erlang_c_sensitivity(
        1e308,
        1e-308,
        1e-307,
        20,
        0.80,
        volume_multipliers=(1e-308, 1.0),
        aht_multipliers=(1.0,),
    )

    assert result["baseline_status"] == "unrepresentable"
    assert result["baseline_feasible"] is None
    assert result["scenarios"][0]["status"] == "feasible"
    assert result["scenarios"][1]["status"] == "unrepresentable"


def test_zero_load_stays_feasible_for_every_sensitivity_case():
    result = erlang_c_sensitivity(0, 1800, 180, 20, 0.95)

    assert result["baseline"]["agents"] == 0
    assert all(row["feasible"] and row["staffing"]["agents"] == 0 for row in result["scenarios"])


@pytest.mark.parametrize(
    "values",
    [(), (0,), (-1,), (math.nan,), (math.inf,), (1.0, 1.0)],
    ids=["empty", "zero", "negative", "nan", "infinity", "duplicate"],
)
def test_sensitivity_rejects_invalid_multiplier_lists(values):
    with pytest.raises(ValueError, match="volume_multipliers"):
        erlang_c_sensitivity(100, 1800, 180, 20, 0.80, volume_multipliers=values)


def test_cli_sensitivity_emits_nine_cases_without_changing_baseline(capsys):
    main(["--mode", "erlang-c", "--sensitivity-pct", "10"])

    report = json.loads(capsys.readouterr().out)
    assert len(report["sensitivity"]["scenarios"]) == 9
    baseline_scenario = next(
        row
        for row in report["sensitivity"]["scenarios"]
        if row["volume_multiplier"] == row["aht_multiplier"] == 1.0
    )
    assert baseline_scenario["staffing"] == report["staffing"]


def test_cli_rejects_sensitivity_for_other_modes():
    with pytest.raises(SystemExit) as error:
        main(["--mode", "hourly", "--sensitivity-pct", "10"])

    assert error.value.code == 2


def test_cli_preserves_feasible_scenarios_when_baseline_is_infeasible(capsys):
    main(
        [
            "--mode",
            "erlang-c",
            "--calls-per-interval",
            "100",
            "--interval-minutes",
            "30",
            "--aht-seconds",
            "180",
            "--max-agents",
            "5",
            "--sensitivity-pct",
            "90",
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert report["staffing"] is None
    assert report["sensitivity"]["baseline_feasible"] is False
    assert any(row["feasible"] is True for row in report["sensitivity"]["scenarios"])


def test_cli_reports_unattainable_target_without_aborting_sensitivity(capsys):
    main(
        [
            "--mode",
            "erlang-c",
            "--target-service-level",
            "1.0",
            "--sensitivity-pct",
            "10",
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert report["staffing"] is None
    assert report["sensitivity"]["baseline_status"] == "infeasible"
    assert all(row["status"] == "infeasible" for row in report["sensitivity"]["scenarios"])


@pytest.mark.parametrize("percent", ["0", "100", "nan", "inf"])
def test_cli_rejects_invalid_sensitivity_percent(percent):
    with pytest.raises(SystemExit) as error:
        main(["--mode", "erlang-c", "--sensitivity-pct", percent])

    assert error.value.code == 2


def test_huge_integer_input_returns_a_clear_value_error():
    with pytest.raises(ValueError, match="calls_per_interval must be finite"):
        erlang_c_metrics(10**10000, 1800, 180, 10, 20)


@pytest.mark.parametrize(
    "args, message",
    [
        ((10, 0, 180, 1, 20), "interval_seconds"),
        ((10, 60, 0, 1, 20), "aht_seconds"),
        ((10, 60, 3, 0, 20), "agents must exceed offered load"),
        ((10, 60, 3, 1, -1), "target_wait_seconds"),
        ((10, 60, 3, True, 20), "agents must be a non-negative integer"),
    ],
)
def test_metrics_reject_invalid_or_unstable_inputs(args, message):
    with pytest.raises((TypeError, ValueError), match=message):
        erlang_c_metrics(*args)


def test_minimum_staffing_rejects_infeasible_service_target():
    with pytest.raises(ValueError, match="unattainable for positive load"):
        minimum_agents_for_service_level(100, 1800, 180, 20, 1.0, max_agents=100)


def test_cli_emits_assumptions_and_queue_metrics(capsys):
    main(
        [
            "--mode",
            "erlang-c",
            "--calls-per-interval",
            "100",
            "--interval-minutes",
            "30",
            "--aht-seconds",
            "180",
            "--target-wait-seconds",
            "20",
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert report["queue_model"] == "stationary M/M/c Erlang C"
    assert report["staffing"]["agents"] > report["staffing"]["offered_load_erlangs"]
    assert "no queue carryover" in report["assumptions"][-1]


def test_cli_rejects_schedule_output_for_erlang_c(tmp_path):
    schedule_path = tmp_path / "schedule.json"
    with pytest.raises(SystemExit) as error:
        main(["--mode", "erlang-c", "--schedule-out", str(schedule_path)])

    assert error.value.code == 2
    assert not schedule_path.exists()
