"""Daily shift-coverage optimization with OR-Tools CP-SAT."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def solve_shift_staffing(
    demand: pd.DataFrame,
    *,
    shift_lengths: Sequence[int] = (8,),
    agents_per_contact: float = 0.08,
    max_agents_per_start: int = 50,
    max_time_seconds: float = 30.0,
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

    for group_index, (_, positions) in enumerate(ordered_groups):
        for slot, original_position in enumerate(positions):
            covering = [
                variable
                for (candidate_group, start, length), variable in shift_vars.items()
                if candidate_group == group_index and start <= slot < start + length
            ]
            model.add(sum(covering) >= required[original_position])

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
    return result, {
        "status": status_name,
        "optimality_proven": status == cp_model.OPTIMAL,
        "solver": "CP-SAT",
        "agent_hours": total_agent_hours,
        "shift_count": total_shifts,
        "shifts": assignments,
    }
