import itertools
import json
import math

import pytest

from staffing.cli import main
from staffing.erlang_a import erlang_a_metrics, minimum_agents_for_abandonment


def test_zero_arrivals_have_no_queue_or_abandonment():
    result = erlang_a_metrics(0, 1800, 180, 120, 4)

    assert result["probability_of_abandonment"] == 0
    assert result["mean_queue_length"] == 0
    assert result["occupancy"] == 0


def test_no_agents_abandons_all_arrivals():
    result = erlang_a_metrics(100, 1800, 180, 120, 0)

    assert result["probability_of_abandonment"] == 1
    assert result["mean_queue_length"] == pytest.approx(100 / 1800 * 120)


def test_mm1_with_unit_service_and_patience_rates_matches_closed_form():
    result = erlang_a_metrics(60, 60, 1, 1, 1)

    assert result["probability_of_wait"] == pytest.approx(1 - 1 / math.e)
    assert result["probability_of_abandonment"] == pytest.approx(1 / math.e)
    assert result["mean_queue_length"] == pytest.approx(1 / math.e)


def test_abandonment_and_wait_probability_fall_with_staffing():
    results = [erlang_a_metrics(100, 1800, 180, 120, agents) for agents in range(4, 15)]

    assert all(
        left["probability_of_abandonment"] >= right["probability_of_abandonment"]
        for left, right in itertools.pairwise(results)
    )
    assert all(
        left["probability_of_wait"] >= right["probability_of_wait"]
        for left, right in itertools.pairwise(results)
    )
    assert all(0 <= result["occupancy"] <= 1 for result in results)


def test_staffing_meets_targets_and_is_minimal():
    result = minimum_agents_for_abandonment(100, 1800, 180, 120, 0.05, max_occupancy=0.85)

    assert result["probability_of_abandonment"] <= 0.05
    assert result["occupancy"] <= 0.85
    previous = erlang_a_metrics(100, 1800, 180, 120, int(result["agents"]) - 1)
    assert previous["probability_of_abandonment"] > 0.05 or previous["occupancy"] > 0.85


def test_invalid_rate_inputs_are_rejected():
    with pytest.raises(ValueError, match="derived arrival"):
        erlang_a_metrics(1e308, 1e-308, 180, 120, 4)


def test_cli_emits_model_and_assumptions(capsys):
    main(["--mode", "erlang-a", "--calls-per-interval", "100"])
    report = json.loads(capsys.readouterr().out)

    assert report["queue_model"] == "stationary M/M/c+M Erlang A"
    assert report["staffing"]["probability_of_abandonment"] <= 0.05
    assert "exponential caller patience" in report["assumptions"][1]
