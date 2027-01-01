"""Steady-state M/M/c queue estimates for one stationary contact interval."""

from __future__ import annotations

import math


def _finite_number(name: str, value: float, *, minimum: float, strict: bool = False) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result) or (result <= minimum if strict else result < minimum):
        relation = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be finite and {relation} {minimum}")
    return result


def _offered_load(calls: float, aht: float, period: float) -> float:
    """Compute calls * AHT / period without avoidable intermediate overflow."""
    if calls == 0:
        return 0.0
    calls_mantissa, calls_exponent = math.frexp(calls)
    aht_mantissa, aht_exponent = math.frexp(aht)
    period_mantissa, period_exponent = math.frexp(period)
    try:
        offered_load = math.ldexp(
            calls_mantissa * aht_mantissa / period_mantissa,
            calls_exponent + aht_exponent - period_exponent,
        )
    except OverflowError as exc:
        raise ValueError("offered load must be finite") from exc
    if not math.isfinite(offered_load):
        raise ValueError("offered load must be finite")
    return offered_load


def erlang_c_metrics(
    calls_per_interval: float,
    interval_seconds: float,
    aht_seconds: float,
    agents: int,
    target_wait_seconds: float,
) -> dict[str, float | int]:
    """Return steady-state occupancy, delay probability, and service level.

    Arrivals follow a Poisson process, service times are exponential, all agents
    share one FIFO queue, and callers do not abandon. The offered load is
    ``calls_per_interval * aht_seconds / interval_seconds`` Erlangs.
    """
    calls = _finite_number("calls_per_interval", calls_per_interval, minimum=0.0)
    period = _finite_number("interval_seconds", interval_seconds, minimum=0.0, strict=True)
    aht = _finite_number("aht_seconds", aht_seconds, minimum=0.0, strict=True)
    threshold = _finite_number("target_wait_seconds", target_wait_seconds, minimum=0.0)
    if not isinstance(agents, int) or isinstance(agents, bool) or agents < 0:
        raise ValueError("agents must be a non-negative integer")

    offered_load = _offered_load(calls, aht, period)
    if offered_load == 0:
        return {
            "agents": agents,
            "offered_load_erlangs": 0.0,
            "occupancy": 0.0,
            "probability_of_wait": 0.0,
            "service_level": 1.0,
        }
    if agents <= offered_load:
        raise ValueError("agents must exceed offered load for a stable Erlang C queue")

    # Erlang B's recursion avoids factorials and remains stable for large loads.
    blocking = 1.0
    for server_count in range(1, agents + 1):
        blocking = offered_load * blocking / (server_count + offered_load * blocking)
    occupancy = offered_load / agents
    probability_of_wait = blocking / (1.0 - occupancy + occupancy * blocking)
    # Divide before multiplying so finite inputs do not overflow in the
    # intermediate ``(agents - offered_load) * threshold`` term.
    wait_exponent = -((agents - offered_load) / aht) * threshold
    service_level = 1.0 - probability_of_wait * math.exp(wait_exponent)
    return {
        "agents": agents,
        "offered_load_erlangs": offered_load,
        "occupancy": occupancy,
        "probability_of_wait": probability_of_wait,
        "service_level": min(1.0, max(0.0, service_level)),
    }


def minimum_agents_for_service_level(
    calls_per_interval: float,
    interval_seconds: float,
    aht_seconds: float,
    target_wait_seconds: float,
    target_service_level: float,
    *,
    max_occupancy: float = 0.85,
    max_agents: int = 500,
) -> dict[str, float | int]:
    """Find the smallest integer staffing level that meets both stated targets."""
    target = _finite_number("target_service_level", target_service_level, minimum=0.0)
    if target > 1:
        raise ValueError("target_service_level must be at most 1")
    occupancy_cap = _finite_number("max_occupancy", max_occupancy, minimum=0.0, strict=True)
    if occupancy_cap >= 1:
        raise ValueError("max_occupancy must be less than 1")
    if not isinstance(max_agents, int) or isinstance(max_agents, bool) or max_agents < 0:
        raise ValueError("max_agents must be a non-negative integer")

    calls = _finite_number("calls_per_interval", calls_per_interval, minimum=0.0)
    period = _finite_number("interval_seconds", interval_seconds, minimum=0.0, strict=True)
    aht = _finite_number("aht_seconds", aht_seconds, minimum=0.0, strict=True)
    threshold = _finite_number("target_wait_seconds", target_wait_seconds, minimum=0.0)
    offered_load = _offered_load(calls, aht, period)
    if offered_load == 0:
        return erlang_c_metrics(calls, period, aht, 0, threshold)
    if target == 1:
        raise ValueError("target_service_level of 1 is unattainable for positive load")

    occupancy_agents = offered_load / occupancy_cap
    if not math.isfinite(occupancy_agents) or occupancy_agents > max_agents:
        raise ValueError(f"no staffing level up to max_agents={max_agents} meets both targets")
    first_candidate = max(math.floor(offered_load) + 1, math.ceil(occupancy_agents))
    for agents in range(first_candidate, max_agents + 1):
        result = erlang_c_metrics(calls, period, aht, agents, threshold)
        if result["occupancy"] <= occupancy_cap and result["service_level"] >= target:
            return result
    raise ValueError(f"no staffing level up to max_agents={max_agents} meets both targets")
