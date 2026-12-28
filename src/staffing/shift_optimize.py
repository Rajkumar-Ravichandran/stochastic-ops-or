"""Daily shift-coverage optimization with OR-Tools CP-SAT."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def _solve_shift_staffing(
    demand: pd.DataFrame,
    *,
    shift_lengths: Sequence[int] = (8,),
    agents_per_contact: float = 0.08,
    max_agents_per_start: int = 50,
    max_time_seconds: float = 30.0,
    scenario_required_agents: np.ndarray | None = None,
    service_confidence: float | None = None,
    max_shortage_hours_per_day: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cover expected hourly demand with fixed-length shifts.

    The solver minimizes paid agent-hours, then the number of shifts. Each
    ``day`` is optimized independently. A shift cannot cross a day boundary.
    Rows must represent consecutive hours within each day. If ``hour`` is
    present, its values define and validate that order. Without ``day`` or
    ``hour``, row order defines one day of consecutive slots.

    Install the optional solver with ``pip install '.[ortools]'``.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:  # pragma: no cover - covered in an env without the extra
        raise ImportError("Install the shift solver with `pip install '.[ortools]'`.") from exc

    if not isinstance(demand, pd.DataFrame):
        raise TypeError("demand must be a pandas DataFrame")
    if "expected_volume" not in demand.columns:
        raise ValueError("demand must include an 'expected_volume' column")
    if demand.empty:
        raise ValueError("demand must include at least one row")
    if not isinstance(agents_per_contact, (int, float)) or isinstance(agents_per_contact, bool):
        raise TypeError("agents_per_contact must be a number")
    if not math.isfinite(agents_per_contact) or agents_per_contact <= 0:
        raise ValueError("agents_per_contact must be a finite positive number")
    if (
        not isinstance(max_agents_per_start, int)
        or isinstance(max_agents_per_start, bool)
        or max_agents_per_start < 0
    ):
        raise ValueError("max_agents_per_start must be a non-negative integer")
    if (
        not isinstance(max_time_seconds, (int, float))
        or isinstance(max_time_seconds, bool)
        or not math.isfinite(max_time_seconds)
        or max_time_seconds <= 0
    ):
        raise ValueError("max_time_seconds must be a finite positive number")
    if isinstance(shift_lengths, (str, bytes)) or not isinstance(shift_lengths, Sequence):
        raise TypeError("shift_lengths must be a sequence of positive integers")
    lengths = tuple(shift_lengths)
    if not lengths:
        raise ValueError("shift_lengths must include at least one shift length")
    if any(not isinstance(length, int) or isinstance(length, bool) for length in lengths):
        raise TypeError("shift_lengths must contain integers")
    if any(length <= 0 for length in lengths):
        raise ValueError("shift_lengths must contain positive integers")
    if len(set(lengths)) != len(lengths):
        raise ValueError("shift_lengths must not contain duplicates")

    volumes = pd.to_numeric(demand["expected_volume"], errors="coerce")
    if (
        volumes.isna().any()
        or not np.isfinite(volumes.to_numpy(dtype=float)).all()
        or (volumes < 0).any()
    ):
        raise ValueError("expected_volume must contain finite non-negative numbers")
    required = [math.ceil(float(value) * agents_per_contact) for value in volumes]

    if "day" in demand.columns:
        if demand["day"].isna().any():
            raise ValueError("day values must not be missing")
        groups = [
            np.asarray(positions, dtype=int)
            for positions in demand.groupby("day", sort=False, dropna=False).indices.values()
        ]
    else:
        groups = [np.arange(len(demand), dtype=int)]

    ordered_groups: list[tuple[Any, list[int]]] = []
    day_values = demand["day"].to_numpy() if "day" in demand.columns else None
    hour_values = demand["hour"].to_numpy() if "hour" in demand.columns else None
    for group_number, positions in enumerate(groups):
        if hour_values is not None:
            group_hours = hour_values[positions]
            if any(
                isinstance(hour, (bool, np.bool_))
                or not isinstance(hour, (int, np.integer, float, np.floating))
                or not math.isfinite(float(hour))
                or float(hour) % 1 != 0
                for hour in group_hours
            ):
                raise ValueError("hour values must be finite integers")
            ordered_positions = sorted(positions.tolist(), key=lambda pos: float(hour_values[pos]))
            ordered_hours = [int(hour_values[pos]) for pos in ordered_positions]
            if ordered_hours != list(
                range(ordered_hours[0], ordered_hours[0] + len(ordered_hours))
            ):
                raise ValueError("hour values must be unique and consecutive within each day")
        else:
            ordered_positions = positions.tolist()
        if not ordered_positions:
            raise ValueError("each day must include at least one hourly row")
        if any(length > len(ordered_positions) for length in lengths):
            raise ValueError("each shift length must fit within every day's demand horizon")
        day = (
            day_values[ordered_positions[0]].item()
            if day_values is not None and hasattr(day_values[ordered_positions[0]], "item")
            else day_values[ordered_positions[0]]
            if day_values is not None
            else group_number
        )
        ordered_groups.append((day, ordered_positions))

    if scenario_required_agents is not None and max_shortage_hours_per_day > min(
        len(positions) for _, positions in ordered_groups
    ):
        raise ValueError("max_shortage_hours_per_day must fit within every day's horizon")

    model = cp_model.CpModel()
    shift_vars: dict[tuple[int, int, int], Any] = {}
    for group_index, (_, positions) in enumerate(ordered_groups):
        for length in lengths:
            for start in range(len(positions) - length + 1):
                key = (group_index, start, length)
                shift_vars[key] = model.new_int_var(
                    0,
                    max_agents_per_start,
                    f"agents_day{group_index}_start{start}_length{length}",
                )

    for group_index, (_, positions) in enumerate(ordered_groups):
        for start in range(len(positions)):
            starts_here = [
                variable
                for (candidate_group, candidate_start, _), variable in shift_vars.items()
                if candidate_group == group_index and candidate_start == start
            ]
            if starts_here:
                model.add(sum(starts_here) <= max_agents_per_start)

    coverage_terms = {
        (group_index, slot): [
            variable
            for (candidate_group, start, length), variable in shift_vars.items()
            if candidate_group == group_index and start <= slot < start + length
        ]
        for group_index, (_, positions) in enumerate(ordered_groups)
        for slot in range(len(positions))
    }

    if scenario_required_agents is None:
        for group_index, (_, positions) in enumerate(ordered_groups):
            for slot, original_position in enumerate(positions):
                model.add(sum(coverage_terms[group_index, slot]) >= required[original_position])
    else:
        if service_confidence is None:
            raise ValueError("service_confidence is required with scenario requirements")
        scenario_count = scenario_required_agents.shape[0]
        allowed_failures = math.floor((1.0 - service_confidence) * scenario_count + 1e-12)
        for group_index, (_, positions) in enumerate(ordered_groups):
            scenario_failures = []
            for scenario_index in range(scenario_count):
                hourly_shortages = []
                for slot, original_position in enumerate(positions):
                    shortfall = model.new_bool_var(
                        f"short_day{group_index}_scenario{scenario_index}_hour{slot}"
                    )
                    scenario_required = int(
                        scenario_required_agents[scenario_index, original_position]
                    )
                    covered_agents = sum(coverage_terms[group_index, slot])
                    model.add(covered_agents >= scenario_required).only_enforce_if(shortfall.Not())
                    model.add(covered_agents <= scenario_required - 1).only_enforce_if(shortfall)
                    hourly_shortages.append(shortfall)

                scenario_failure = model.new_bool_var(
                    f"failure_day{group_index}_scenario{scenario_index}"
                )
                shortage_hours = sum(hourly_shortages)
                model.add(shortage_hours <= max_shortage_hours_per_day).only_enforce_if(
                    scenario_failure.Not()
                )
                model.add(shortage_hours >= max_shortage_hours_per_day + 1).only_enforce_if(
                    scenario_failure
                )
                scenario_failures.append(scenario_failure)
            model.add(sum(scenario_failures) <= allowed_failures)

    max_shifts = max_agents_per_start * sum(len(positions) for _, positions in ordered_groups)
    tie_break_weight = max_shifts + 1
    shift_count = sum(shift_vars.values())
    agent_hours = sum(length * variable for (_, _, length), variable in shift_vars.items())
    model.minimize(agent_hours * tie_break_weight + shift_count)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(max_time_seconds)
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    status = solver.solve(model)
    status_name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"shift optimizer did not find a feasible schedule: {status_name}")

    composite_objective = round(solver.objective_value)
    composite_best_bound = (
        float(composite_objective)
        if status == cp_model.OPTIMAL
        else min(float(solver.best_objective_bound), float(composite_objective))
    )
    composite_gap = max(0.0, composite_objective - composite_best_bound)

    coverage = [0] * len(demand)
    assignments: list[dict[str, int]] = []
    for (group_index, start, length), variable in shift_vars.items():
        count = solver.value(variable)
        if count <= 0:
            continue
        day, positions = ordered_groups[group_index]
        for original_position in positions[start : start + length]:
            coverage[original_position] += count
        assignment = {"day": day, "start_slot": start, "shift_hours": length, "agents": count}
        if hour_values is not None:
            assignment["start_hour"] = int(hour_values[positions[start]])
        assignments.append(assignment)

    result = demand.copy()
    result["required_agents"] = required
    result["agents"] = coverage
    result["shortfall_plan"] = [
        max(0, needed - supplied) for needed, supplied in zip(required, coverage)
    ]
    total_agent_hours = sum(item["shift_hours"] * item["agents"] for item in assignments)
    total_shifts = sum(item["agents"] for item in assignments)
    meta = {
        "status": status_name,
        "optimality_proven": status == cp_model.OPTIMAL,
        "solver": "CP-SAT",
        "solver_wall_time_seconds": round(float(solver.wall_time), 6),
        "composite_objective_value": composite_objective,
        "composite_best_objective_bound": round(composite_best_bound, 6),
        "composite_objective_gap": round(composite_gap, 6),
        "composite_relative_gap": round(composite_gap / max(1, abs(composite_objective)), 8),
        "agent_hours": total_agent_hours,
        "shift_count": total_shifts,
        "shifts": assignments,
    }
    if scenario_required_agents is not None:
        scenario_count = scenario_required_agents.shape[0]
        allowed_failures = math.floor((1.0 - float(service_confidence)) * scenario_count + 1e-12)
        day_results = []
        for group_index, (day, positions) in enumerate(ordered_groups):
            # Recompute the empirical count from the returned schedule. This
            # keeps the report independent of CP-SAT's variable-name internals.
            schedule_agents = result["agents"].to_numpy(dtype=int)[positions]
            scenario_requirements = scenario_required_agents[:, positions]
            undercovered_hours = scenario_requirements > schedule_agents[None, :]
            failure_count = int((undercovered_hours.sum(axis=1) > max_shortage_hours_per_day).sum())
            day_results.append(
                {
                    "day": day,
                    "failure_scenarios": failure_count,
                    "compliance_rate": round(1.0 - failure_count / scenario_count, 6),
                }
            )
        meta["scenario_chance_constraint"] = {
            "confidence_target": float(service_confidence),
            "scenarios": scenario_count,
            "allowed_failure_scenarios_per_day": allowed_failures,
            "max_shortage_hours_per_day": max_shortage_hours_per_day,
            "training_results_by_day": day_results,
        }
    return result, meta


def solve_shift_staffing(
    demand: pd.DataFrame,
    *,
    shift_lengths: Sequence[int] = (8,),
    agents_per_contact: float = 0.08,
    max_agents_per_start: int = 50,
    max_time_seconds: float = 30.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cover expected hourly demand with fixed-length shifts."""
    return _solve_shift_staffing(
        demand,
        shift_lengths=shift_lengths,
        agents_per_contact=agents_per_contact,
        max_agents_per_start=max_agents_per_start,
        max_time_seconds=max_time_seconds,
    )


def solve_chance_constrained_shift_staffing(
    demand: pd.DataFrame,
    scenario_demands: np.ndarray,
    *,
    service_confidence: float = 0.95,
    max_shortage_hours_per_day: int = 1,
    shift_lengths: Sequence[int] = (8,),
    agents_per_contact: float = 0.08,
    max_agents_per_start: int = 50,
    max_time_seconds: float = 30.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Minimize shift hours under a sample-based daily shortage constraint.

    Each scenario is one simulated demand horizon in input-row order. For
    every day, the selected schedule may have no more than
    ``max_shortage_hours_per_day`` under-capacity hours in at least the
    requested share of planning scenarios. This is an empirical planning
    constraint. It does not provide an out-of-sample probability guarantee.
    """
    if not isinstance(demand, pd.DataFrame):
        raise TypeError("demand must be a pandas DataFrame")
    if demand.empty:
        raise ValueError("demand must include at least one row")
    try:
        scenarios = np.asarray(scenario_demands)
    except (TypeError, ValueError) as exc:
        raise ValueError("scenario_demands must be a rectangular numeric array") from exc
    if scenarios.ndim != 2 or scenarios.shape[1] != len(demand) or scenarios.shape[0] < 2:
        raise ValueError("scenario_demands must have shape (at least 2, len(demand))")
    if np.issubdtype(scenarios.dtype, np.bool_):
        raise ValueError("scenario_demands must contain finite non-negative integers")
    try:
        numeric_scenarios = scenarios.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("scenario_demands must contain finite non-negative integers") from exc
    if (
        not np.isfinite(numeric_scenarios).all()
        or (numeric_scenarios < 0).any()
        or (numeric_scenarios % 1 != 0).any()
    ):
        raise ValueError("scenario_demands must contain finite non-negative integers")
    if not isinstance(service_confidence, (int, float)) or isinstance(service_confidence, bool):
        raise TypeError("service_confidence must be a number")
    if not math.isfinite(service_confidence) or not 0 < service_confidence <= 1:
        raise ValueError("service_confidence must be finite and in the range (0, 1]")
    if (
        not isinstance(max_shortage_hours_per_day, int)
        or isinstance(max_shortage_hours_per_day, bool)
        or max_shortage_hours_per_day < 0
    ):
        raise ValueError("max_shortage_hours_per_day must be a non-negative integer")
    if not isinstance(agents_per_contact, (int, float)) or isinstance(agents_per_contact, bool):
        raise TypeError("agents_per_contact must be a number")
    if not math.isfinite(agents_per_contact) or agents_per_contact <= 0:
        raise ValueError("agents_per_contact must be a finite positive number")
    with np.errstate(over="ignore", invalid="ignore"):
        required = np.ceil(numeric_scenarios * agents_per_contact)
    if not np.isfinite(required).all() or (required > np.iinfo(np.int32).max).any():
        raise ValueError("scenario demand exceeds the supported staffing range")
    if "day" in demand:
        if demand["day"].isna().any():
            raise ValueError("day values must not be missing")
        groups = [
            np.asarray(positions, dtype=int)
            for positions in demand.groupby("day", sort=False, dropna=False).indices.values()
        ]
    else:
        groups = [np.arange(len(demand), dtype=int)]

    agent_counts = np.zeros(len(demand), dtype=int)
    required_counts = np.zeros(len(demand), dtype=int)
    shortfall_counts = np.zeros(len(demand), dtype=int)
    assignments: list[dict[str, int]] = []
    day_results: list[dict[str, Any]] = []
    statuses = []
    diagnostics: list[dict[str, Any]] = []
    for positions in groups:
        day_schedule, day_meta = _solve_shift_staffing(
            demand.iloc[positions].copy(),
            shift_lengths=shift_lengths,
            agents_per_contact=agents_per_contact,
            max_agents_per_start=max_agents_per_start,
            max_time_seconds=max_time_seconds,
            scenario_required_agents=required[:, positions].astype(np.int64),
            service_confidence=float(service_confidence),
            max_shortage_hours_per_day=max_shortage_hours_per_day,
        )
        agent_counts[positions] = day_schedule["agents"].to_numpy(dtype=int)
        required_counts[positions] = day_schedule["required_agents"].to_numpy(dtype=int)
        shortfall_counts[positions] = day_schedule["shortfall_plan"].to_numpy(dtype=int)
        assignments.extend(day_meta["shifts"])
        day_results.extend(day_meta["scenario_chance_constraint"]["training_results_by_day"])
        statuses.append(day_meta["status"])
        diagnostics.append(
            {
                "day": day_meta["scenario_chance_constraint"]["training_results_by_day"][0]["day"],
                "status": day_meta["status"],
                "optimality_proven": day_meta["optimality_proven"],
                "solver_wall_time_seconds": day_meta["solver_wall_time_seconds"],
                "composite_objective_value": day_meta["composite_objective_value"],
                "composite_best_objective_bound": day_meta["composite_best_objective_bound"],
                "composite_objective_gap": day_meta["composite_objective_gap"],
                "composite_relative_gap": day_meta["composite_relative_gap"],
            }
        )

    result = demand.copy()
    result["required_agents"] = required_counts
    result["agents"] = agent_counts
    result["shortfall_plan"] = shortfall_counts
    agent_hours = sum(item["shift_hours"] * item["agents"] for item in assignments)
    shift_count = sum(item["agents"] for item in assignments)
    return result, {
        "status": "OPTIMAL" if all(status == "OPTIMAL" for status in statuses) else "FEASIBLE",
        "optimality_proven": all(status == "OPTIMAL" for status in statuses),
        "solver": "CP-SAT",
        "solver_wall_time_seconds": round(
            sum(day["solver_wall_time_seconds"] for day in diagnostics), 6
        ),
        "daily_solver_diagnostics": diagnostics,
        "agent_hours": agent_hours,
        "shift_count": shift_count,
        "shifts": assignments,
        "scenario_chance_constraint": {
            "confidence_target": float(service_confidence),
            "scenarios": int(required.shape[0]),
            "allowed_failure_scenarios_per_day": math.floor(
                (1.0 - float(service_confidence)) * required.shape[0] + 1e-12
            ),
            "max_shortage_hours_per_day": max_shortage_hours_per_day,
            "training_results_by_day": day_results,
        },
    }
