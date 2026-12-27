"""CLI."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from staffing.demand import generate_hourly_demand, simulate_realized
from staffing.optimize import simulate_service_level, solve_staffing
from staffing.shift_optimize import solve_shift_staffing


def _percentile(sorted_values: list[float], pct: float) -> float:
    position = (len(sorted_values) - 1) * pct / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _parse_shift_lengths(value: str) -> tuple[int, ...]:
    try:
        lengths = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shift lengths must be comma-separated integers") from exc
    if not lengths or any(length <= 0 for length in lengths):
        raise argparse.ArgumentTypeError("shift lengths must be positive integers")
    if len(set(lengths)) != len(lengths):
        raise argparse.ArgumentTypeError("shift lengths must not contain duplicates")
    return lengths


def _summarize_service_levels(levels: list[float]) -> dict[str, float]:
    ordered = sorted(levels)
    return {
        "mean": round(sum(levels) / len(levels), 4),
        "p05": round(_percentile(ordered, 5), 4),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stochastic staffing OR demo")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mc", type=int, default=200, help="Monte Carlo replications")
    parser.add_argument(
        "--mode",
        choices=("hourly", "shift", "compare"),
        default="hourly",
        help="hourly independent staffing or fixed-length shift coverage",
    )
    parser.add_argument(
        "--shift-lengths",
        type=_parse_shift_lengths,
        default=(8,),
        help="comma-separated shift lengths in hours for --mode shift (default: 8)",
    )
    parser.add_argument("--max-agents-per-start", type=int, default=50)
    parser.add_argument(
        "--schedule-out",
        type=Path,
        help="optional JSON file for hourly coverage and chosen shift assignments",
    )
    args = parser.parse_args(argv)
    if args.mc <= 0:
        parser.error("--mc must be a positive integer")
    if args.days <= 0:
        parser.error("--days must be a positive integer")
    if args.seed < 0:
        parser.error("--seed must be a non-negative integer")
    if args.max_agents_per_start < 0:
        parser.error("--max-agents-per-start must be a non-negative integer")

    demand = generate_hourly_demand(args.days, seed=args.seed)
    if args.mode == "hourly":
        schedule, opt = solve_staffing(demand)
        levels = []
        for s in range(args.mc):
            realized = simulate_realized(demand, seed=args.seed + s + 1)
            levels.append(simulate_service_level(schedule, realized)["service_level"])
        ordered_levels = sorted(levels)
        report = {
            "optimizer": opt,
            "service_level_mean": round(sum(levels) / len(levels), 4),
            "service_level_p05": round(_percentile(ordered_levels, 5), 4),
            "agent_hours": int(schedule["agents"].sum()),
        }
        plans = {"hourly": (schedule, opt)}
    elif args.mode == "shift":
        schedule, opt = solve_shift_staffing(
            demand,
            shift_lengths=args.shift_lengths,
            max_agents_per_start=args.max_agents_per_start,
        )
        levels = []
        for s in range(args.mc):
            realized = simulate_realized(demand, seed=args.seed + s + 1)
            levels.append(simulate_service_level(schedule, realized)["service_level"])
        report = {
            "staffing_mode": args.mode,
            "optimizer": {key: value for key, value in opt.items() if key != "shifts"},
            "service_level": _summarize_service_levels(levels),
            "agent_hours": opt["agent_hours"],
        }
        plans = {"shift": (schedule, opt)}
    else:
        hourly_schedule, hourly_opt = solve_staffing(demand)
        shift_schedule, shift_opt = solve_shift_staffing(
            demand,
            shift_lengths=args.shift_lengths,
            max_agents_per_start=args.max_agents_per_start,
        )
        hourly_levels = []
        shift_levels = []
        differences = []
        for s in range(args.mc):
            realized = simulate_realized(demand, seed=args.seed + s + 1)
            hourly_level = simulate_service_level(hourly_schedule, realized)["service_level"]
            shift_level = simulate_service_level(shift_schedule, realized)["service_level"]
            hourly_levels.append(hourly_level)
            shift_levels.append(shift_level)
            differences.append(shift_level - hourly_level)
        report = {
            "staffing_mode": "compare",
            "monte_carlo_runs": args.mc,
            "agent_hours": {
                "hourly": int(hourly_schedule["agents"].sum()),
                "shift": shift_opt["agent_hours"],
            },
            "service_level": {
                "hourly": _summarize_service_levels(hourly_levels),
                "shift": _summarize_service_levels(shift_levels),
            },
            "paired_shift_minus_hourly": {
                "mean": round(sum(differences) / len(differences), 4),
                "p05": round(_percentile(sorted(differences), 5), 4),
                "p95": round(_percentile(sorted(differences), 95), 4),
            },
            "shift_optimizer": {key: value for key, value in shift_opt.items() if key != "shifts"},
        }
        plans = {"hourly": (hourly_schedule, hourly_opt), "shift": (shift_schedule, shift_opt)}

    if args.schedule_out:
        plan_data = {
            "staffing_mode": args.mode,
            "plans": {
                name: {
                    "hourly_coverage": json.loads(schedule.to_json(orient="records")),
                    "shifts": opt.get("shifts", []),
                }
                for name, (schedule, opt) in plans.items()
            },
        }
        args.schedule_out.parent.mkdir(parents=True, exist_ok=True)
        args.schedule_out.write_text(
            json.dumps(plan_data, indent=2, default=str) + "\n", encoding="utf-8"
        )
        report["schedule_file"] = str(args.schedule_out)
    report["inputs"] = {
        "days": args.days,
        "seed": args.seed,
        "monte_carlo_runs": args.mc,
        "mode": args.mode,
        "shift_lengths": list(args.shift_lengths) if args.mode != "hourly" else None,
        "max_agents_per_start": args.max_agents_per_start if args.mode != "hourly" else None,
        "agents_per_contact": 0.08,
        "hourly_max_agents": 50,
        "hourly_cost_per_agent_hour": 35.0,
        "hourly_shortfall_cost_per_contact": 4.0,
        "shift_solver_time_limit_seconds": 30.0 if args.mode != "hourly" else None,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
