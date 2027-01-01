import itertools
import json
import math

import pytest

from staffing.cli import main
from staffing.erlang_c import erlang_c_metrics, minimum_agents_for_service_level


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


def test_tiny_occupancy_cap_reports_infeasible_limit_without_overflow():
    with pytest.raises(ValueError, match="no staffing level up to max_agents=500"):
        minimum_agents_for_service_level(1, 1, 1, 1, 0.8, max_occupancy=5e-324)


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
