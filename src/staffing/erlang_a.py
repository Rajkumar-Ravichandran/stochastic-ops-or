"""Steady-state M/M/c+M queue estimates with caller abandonment."""

from __future__ import annotations

import math


def erlang_a_metrics(
    calls_per_interval: float,
    interval_seconds: float,
    aht_seconds: float,
    patience_seconds: float,
    agents: int,
) -> dict[str, float | int]:
    """Estimate queue and abandonment metrics under the Erlang A model.

    Arrivals are Poisson. Service times and caller patience are independent
    exponentials. Waiting callers abandon at rate ``1 / patience_seconds``.
    A single shared queue is assumed. The stationary birth-death probabilities
    are summed in log space until a geometric bound on the omitted tail is
    below 1e-13.
    """
    values = {
        "calls_per_interval": calls_per_interval,
        "interval_seconds": interval_seconds,
        "aht_seconds": aht_seconds,
        "patience_seconds": patience_seconds,
    }
    for name, value in values.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"{name} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if value < 0 or (name != "calls_per_interval" and value == 0):
            relation = "positive" if name != "calls_per_interval" else "non-negative"
            raise ValueError(f"{name} must be {relation}")
    if not isinstance(agents, int) or isinstance(agents, bool) or agents < 0:
        raise ValueError("agents must be a non-negative integer")

    arrival_rate = calls_per_interval / interval_seconds
    service_rate = 1.0 / aht_seconds
    patience_rate = 1.0 / patience_seconds
    offered_load = arrival_rate / service_rate
    if (
        not math.isfinite(arrival_rate)
        or arrival_rate < 0
        or not all(math.isfinite(rate) and rate > 0 for rate in (service_rate, patience_rate))
    ):
        raise ValueError("derived arrival, service, and patience rates must be finite and positive")
    if not math.isfinite(offered_load):
        raise ValueError("offered load must be finite")
    if arrival_rate == 0:
        return {
            "agents": agents,
            "offered_load_erlangs": 0.0,
            "occupancy": 0.0,
            "probability_of_wait": 0.0,
            "probability_of_abandonment": 0.0,
            "mean_queue_length": 0.0,
            "mean_wait_seconds": 0.0,
        }
    if agents == 0:
        return {
            "agents": 0,
            "offered_load_erlangs": offered_load,
            "occupancy": 0.0,
            "probability_of_wait": 1.0,
            "probability_of_abandonment": 1.0,
            "mean_queue_length": arrival_rate / patience_rate,
            "mean_wait_seconds": 1.0 / patience_rate,
        }

    # State n is the number of calls in service and in the waiting queue.
    # The death rate is min(n, c) * mu plus (n-c)^+ * theta.
    log_weights = [0.0]
    maximum_log_weight = 0.0
    state = 0
    while state < 100_000:
        next_state = state + 1
        departures = (
            min(next_state, agents) * service_rate + max(0, next_state - agents) * patience_rate
        )
        next_log_weight = log_weights[-1] + math.log(arrival_rate) - math.log(departures)
        log_weights.append(next_log_weight)
        maximum_log_weight = max(maximum_log_weight, next_log_weight)
        state = next_state
        if state > agents:
            ratio = arrival_rate / (agents * service_rate + (state - agents + 1) * patience_rate)
            last_scaled = math.exp(log_weights[-1] - maximum_log_weight)
            if ratio < 1:
                tail_bound = last_scaled * ratio / (1 - ratio)
                if tail_bound <= 1e-13:
                    break
    else:
        raise ValueError("stationary distribution did not converge within 100000 states")

    weights = [math.exp(weight - maximum_log_weight) for weight in log_weights]
    normalizer = math.fsum(weights)
    probabilities = [weight / normalizer for weight in weights]
    probability_of_wait = math.fsum(probabilities[agents:])
    mean_queue_length = math.fsum(
        max(0, index - agents) * probability for index, probability in enumerate(probabilities)
    )
    abandonment_rate = patience_rate * mean_queue_length
    probability_of_abandonment = min(1.0, max(0.0, abandonment_rate / arrival_rate))
    mean_wait_seconds = mean_queue_length / arrival_rate
    return {
        "agents": agents,
        "offered_load_erlangs": offered_load,
        "occupancy": math.fsum(
            min(index, agents) * probability for index, probability in enumerate(probabilities)
        )
        / agents,
        "probability_of_wait": probability_of_wait,
        "probability_of_abandonment": probability_of_abandonment,
        "mean_queue_length": mean_queue_length,
        "mean_wait_seconds": mean_wait_seconds,
    }


def minimum_agents_for_abandonment(
    calls_per_interval: float,
    interval_seconds: float,
    aht_seconds: float,
    patience_seconds: float,
    target_abandonment: float,
    *,
    max_occupancy: float = 0.85,
    max_agents: int = 500,
) -> dict[str, float | int]:
    """Find the smallest staffing level that meets abandonment and occupancy targets."""
    for name, value in (
        ("target_abandonment", target_abandonment),
        ("max_occupancy", max_occupancy),
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be finite")
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if max_occupancy == 0:
        raise ValueError("max_occupancy must be greater than zero")
    if not isinstance(max_agents, int) or isinstance(max_agents, bool) or max_agents < 0:
        raise ValueError("max_agents must be a non-negative integer")
    for agents in range(max_agents + 1):
        result = erlang_a_metrics(
            calls_per_interval, interval_seconds, aht_seconds, patience_seconds, agents
        )
        if (
            result["probability_of_abandonment"] <= target_abandonment
            and result["occupancy"] <= max_occupancy
        ):
            return result
    raise ValueError(f"no staffing level up to max_agents={max_agents} meets both targets")
