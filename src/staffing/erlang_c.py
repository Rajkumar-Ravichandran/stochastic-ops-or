"""Steady-state M/M/c queue estimates for one stationary contact interval."""

from __future__ import annotations

import math


class _StaffingLimitError(ValueError):
    """No whole-agent count within the configured search limit meets both targets."""


class _UnrepresentableErlangError(ValueError):
    """The offered load is outside the finite range of a Python float."""


class _UnattainableServiceTargetError(ValueError):
    """A positive-load queue cannot attain a service target of exactly one."""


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
        raise _UnrepresentableErlangError("offered load must be finite") from exc
    if not math.isfinite(offered_load):
        raise _UnrepresentableErlangError("offered load must be finite")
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
    if threshold == 0:
        service_level = 1.0 - probability_of_wait
    else:
        gap_mantissa, gap_exponent = math.frexp(agents - offered_load)
        threshold_mantissa, threshold_exponent = math.frexp(threshold)
        aht_mantissa, aht_exponent = math.frexp(aht)
        try:
            wait_exponent = -math.ldexp(
                gap_mantissa * threshold_mantissa / aht_mantissa,
                gap_exponent + threshold_exponent - aht_exponent,
            )
        except OverflowError:
            wait_exponent = -math.inf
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
        raise _UnattainableServiceTargetError(
            "target_service_level of 1 is unattainable for positive load"
        )

    occupancy_agents = offered_load / occupancy_cap
    if not math.isfinite(occupancy_agents) or occupancy_agents > max_agents:
        raise _StaffingLimitError(
            f"no staffing level up to max_agents={max_agents} meets both targets"
        )
    first_candidate = max(math.floor(offered_load) + 1, math.ceil(occupancy_agents))
    for agents in range(first_candidate, max_agents + 1):
        result = erlang_c_metrics(calls, period, aht, agents, threshold)
        if result["occupancy"] <= occupancy_cap and result["service_level"] >= target:
            return result
    raise _StaffingLimitError(f"no staffing level up to max_agents={max_agents} meets both targets")


def _sensitivity_multipliers(name: str, values: tuple[float, ...]) -> tuple[float, ...]:
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f"{name} must be a non-empty list of positive multipliers")
    if len(values) > 25:
        raise ValueError(f"{name} cannot contain more than 25 multipliers")
    multipliers = tuple(
        _finite_number(f"{name}[{index}]", value, minimum=0.0, strict=True)
        for index, value in enumerate(values)
    )
    if len(set(multipliers)) != len(multipliers):
        raise ValueError(f"{name} must not contain duplicate multipliers")
    return multipliers


def erlang_c_sensitivity(
    calls_per_interval: float,
    interval_seconds: float,
    aht_seconds: float,
    target_wait_seconds: float,
    target_service_level: float,
    *,
    volume_multipliers: tuple[float, ...] = (0.9, 1.0, 1.1),
    aht_multipliers: tuple[float, ...] = (0.9, 1.0, 1.1),
    max_occupancy: float = 0.85,
    max_agents: int = 500,
) -> dict[str, object]:
    """Evaluate a deterministic grid of call-volume and AHT multipliers.

    Scenarios are sensitivity cases, not probabilistic forecasts. An infeasible
    scenario remains in the report, with metrics at the agent cap when the queue
    is stable at that cap.
    """
    volume_values = _sensitivity_multipliers("volume_multipliers", volume_multipliers)
    aht_values = _sensitivity_multipliers("aht_multipliers", aht_multipliers)
    if len(volume_values) * len(aht_values) > 100:
        raise ValueError("sensitivity grid cannot contain more than 100 scenarios")

    calls = _finite_number("calls_per_interval", calls_per_interval, minimum=0.0)
    period = _finite_number("interval_seconds", interval_seconds, minimum=0.0, strict=True)
    aht = _finite_number("aht_seconds", aht_seconds, minimum=0.0, strict=True)
    threshold = _finite_number("target_wait_seconds", target_wait_seconds, minimum=0.0)
    try:
        baseline = minimum_agents_for_service_level(
            calls,
            period,
            aht,
            threshold,
            target_service_level,
            max_occupancy=max_occupancy,
            max_agents=max_agents,
        )
    except _StaffingLimitError as exc:
        baseline = None
        baseline_status = "infeasible"
        baseline_feasible: bool | None = False
        baseline_reason = str(exc)
        base_load = _offered_load(calls, aht, period)
        baseline_at_capacity = (
            erlang_c_metrics(calls, period, aht, max_agents, threshold)
            if base_load > 0 and max_agents > base_load
            else None
        )
    except _UnattainableServiceTargetError as exc:
        baseline = None
        baseline_status = "infeasible"
        baseline_feasible = False
        baseline_reason = str(exc)
        baseline_at_capacity = None
    except _UnrepresentableErlangError as exc:
        baseline = None
        baseline_status = "unrepresentable"
        baseline_feasible = None
        baseline_reason = str(exc)
        baseline_at_capacity = None
    else:
        baseline_status = "feasible"
        baseline_feasible = True
        baseline_reason = None
        baseline_at_capacity = None

    scenarios: list[dict[str, object]] = []
    for volume_multiplier in volume_values:
        for aht_multiplier in aht_values:
            scenario_calls = calls * volume_multiplier
            scenario_aht = aht * aht_multiplier
            calls_unrepresentable = not math.isfinite(scenario_calls) or (
                calls > 0 and scenario_calls == 0
            )
            aht_unrepresentable = not math.isfinite(scenario_aht) or (aht > 0 and scenario_aht == 0)
            unrepresentable = calls_unrepresentable or aht_unrepresentable
            scenario = {
                "volume_multiplier": volume_multiplier,
                "aht_multiplier": aht_multiplier,
                "calls_per_interval": None if calls_unrepresentable else scenario_calls,
                "aht_seconds": None if aht_unrepresentable else scenario_aht,
            }
            if unrepresentable:
                scenario.update(
                    {
                        "feasible": None,
                        "status": "unrepresentable",
                        "offered_load_erlangs": None,
                        "agent_change": None,
                        "staffing": None,
                        "staffing_at_max_agents": None,
                        "reason": (
                            "a scaled input is outside the finite numeric range; staffing was not evaluated"
                        ),
                    }
                )
                scenarios.append(scenario)
                continue
            try:
                staffing = minimum_agents_for_service_level(
                    scenario_calls,
                    period,
                    scenario_aht,
                    threshold,
                    target_service_level,
                    max_occupancy=max_occupancy,
                    max_agents=max_agents,
                )
            except _UnrepresentableErlangError as exc:
                scenario.update(
                    {
                        "feasible": None,
                        "status": "unrepresentable",
                        "offered_load_erlangs": None,
                        "agent_change": None,
                        "staffing": None,
                        "staffing_at_max_agents": None,
                        "reason": str(exc),
                    }
                )
                scenarios.append(scenario)
                continue
            except _UnattainableServiceTargetError as exc:
                scenario.update(
                    {
                        "feasible": False,
                        "status": "infeasible",
                        "offered_load_erlangs": _offered_load(scenario_calls, scenario_aht, period),
                        "agent_change": None,
                        "staffing": None,
                        "staffing_at_max_agents": None,
                        "reason": str(exc),
                    }
                )
                scenarios.append(scenario)
                continue
            except _StaffingLimitError as exc:
                offered_load = _offered_load(scenario_calls, scenario_aht, period)
                at_capacity = (
                    erlang_c_metrics(
                        scenario_calls,
                        period,
                        scenario_aht,
                        max_agents,
                        threshold,
                    )
                    if offered_load > 0 and max_agents > offered_load
                    else None
                )
                scenario.update(
                    {
                        "feasible": False,
                        "status": "infeasible",
                        "offered_load_erlangs": offered_load,
                        "agent_change": None,
                        "staffing": None,
                        "staffing_at_max_agents": at_capacity,
                        "reason": str(exc),
                    }
                )
            else:
                scenario.update(
                    {
                        "feasible": True,
                        "status": "feasible",
                        "offered_load_erlangs": staffing["offered_load_erlangs"],
                        "agent_change": (
                            int(staffing["agents"]) - int(baseline["agents"])
                            if baseline is not None
                            else None
                        ),
                        "staffing": staffing,
                        "staffing_at_max_agents": None,
                        "reason": None,
                    }
                )
            scenarios.append(scenario)

    return {
        "baseline": baseline,
        "baseline_status": baseline_status,
        "baseline_feasible": baseline_feasible,
        "baseline_reason": baseline_reason,
        "baseline_at_max_agents": baseline_at_capacity,
        "scenario_basis": (
            "Deterministic volume and AHT multipliers; these scenarios have no assigned probabilities."
        ),
        "volume_multipliers": list(volume_values),
        "aht_multipliers": list(aht_values),
        "scenarios": scenarios,
    }
