"""CLI."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from staffing.demand import (
    estimate_hourly_demand_quantile,
    generate_hourly_demand,
    simulate_realized,
)
from staffing.optimize import (
    DEFAULT_AGENTS_PER_CONTACT,
    simulate_service_level,
    solve_staffing,
)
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


def _bootstrap_mean_interval(
    values: list[float], *, seed: int, resamples: int = 2000
) -> dict[str, float]:
    if len(values) < 2:
        raise ValueError("at least two validation replications are required for an interval")
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=float)
    for index in range(resamples):
        means[index] = rng.choice(array, size=len(array), replace=True).mean()
    low, high = np.quantile(means, [0.025, 0.975], method="linear")
    return {"low": round(float(low), 4), "high": round(float(high), 4)}


def _hourly_demand_coverage_rate(
    schedule, realized, *, agents_per_contact: float = DEFAULT_AGENTS_PER_CONTACT
) -> float:
    capacity = schedule["agents"].to_numpy(dtype=float) / agents_per_contact
    volume = realized["realized_volume"].to_numpy(dtype=float)
    return float(np.mean(volume <= capacity))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stochastic staffing OR demo")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mc", type=int, default=200, help="Monte Carlo replications")
    parser.add_argument(
        "--mode",
        choices=("hourly", "shift", "compare", "quantile-shift"),
        default="hourly",
        help="hourly, expected-demand shift, paired comparison, or per-hour quantile shift planning",
    )
    parser.add_argument(
        "--shift-lengths",
        type=_parse_shift_lengths,
        default=(8,),
        help="comma-separated shift lengths in hours for --mode shift (default: 8)",
    )
    parser.add_argument("--max-agents-per-start", type=int, default=50)
    parser.add_argument(
        "--planning-mc",
        type=int,
        default=1000,
        help="Poisson planning draws for --mode quantile-shift",
    )
    parser.add_argument(
        "--coverage-quantile",
        type=float,
        default=0.95,
        help="per-hour demand quantile for --mode quantile-shift (0, 1]",
    )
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
    if args.mode == "quantile-shift":
        if args.mc < 2:
            parser.error("--mc must be at least 2 for quantile-shift validation")
        if args.planning_mc <= 0:
            parser.error("--planning-mc must be a positive integer")
        if not math.isfinite(args.coverage_quantile) or not 0 < args.coverage_quantile <= 1:
            parser.error("--coverage-quantile must be finite and in the range (0, 1]")

    demand_seed = args.seed
    planning_seed = None
    validation_seeds = None
    if args.mode == "quantile-shift":
        demand_sequence, planning_sequence, validation_sequence = np.random.SeedSequence(
            args.seed
        ).spawn(3)
        demand_seed = int(demand_sequence.generate_state(1, dtype=np.uint32)[0])
        planning_seed = int(planning_sequence.generate_state(1, dtype=np.uint32)[0])
        validation_seeds = [
            int(child.generate_state(1, dtype=np.uint32)[0])
            for child in validation_sequence.spawn(args.mc)
        ]

    demand = generate_hourly_demand(args.days, seed=demand_seed)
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
    elif args.mode == "quantile-shift":
        quantile_volume = estimate_hourly_demand_quantile(
            demand,
            planning_scenarios=args.planning_mc,
            quantile=args.coverage_quantile,
            seed=planning_seed,
        )
        quantile_demand = demand.copy()
        quantile_demand["expected_volume"] = quantile_volume

        hourly_schedule, hourly_opt = solve_staffing(demand)
        expected_shift_schedule, expected_shift_opt = solve_shift_staffing(
            demand,
            shift_lengths=args.shift_lengths,
            max_agents_per_start=args.max_agents_per_start,
        )
        quantile_shift_schedule, quantile_shift_opt = solve_shift_staffing(
            quantile_demand,
            shift_lengths=args.shift_lengths,
            max_agents_per_start=args.max_agents_per_start,
        )
        quantile_shift_schedule["expected_volume"] = demand["expected_volume"].to_numpy()
        quantile_shift_schedule["coverage_target_volume"] = quantile_volume

        assert validation_seeds is not None
        levels = {"hourly": [], "expected_shift": [], "quantile_shift": []}
        coverage_rates = {name: [] for name in levels}
        paired_quantile_minus_expected = []
        paired_quantile_minus_hourly = []
        schedules = {
            "hourly": hourly_schedule,
            "expected_shift": expected_shift_schedule,
            "quantile_shift": quantile_shift_schedule,
        }
        for scenario in range(args.mc):
            realized = simulate_realized(demand, seed=validation_seeds[scenario])
            for name, schedule in schedules.items():
                service_level = simulate_service_level(schedule, realized)["service_level"]
                levels[name].append(service_level)
                coverage_rates[name].append(_hourly_demand_coverage_rate(schedule, realized))
            paired_quantile_minus_expected.append(
                levels["quantile_shift"][-1] - levels["expected_shift"][-1]
            )
            paired_quantile_minus_hourly.append(levels["quantile_shift"][-1] - levels["hourly"][-1])

        bootstrap_seed = int(
            np.random.SeedSequence([args.seed, args.mc, args.planning_mc]).generate_state(
                1, dtype=np.uint32
            )[0]
        )
        service_summary = {
            name: {
                **_summarize_service_levels(values),
                "mean_ci95_conditional_on_plan": _bootstrap_mean_interval(
                    values, seed=bootstrap_seed + offset
                ),
            }
            for offset, (name, values) in enumerate(levels.items())
        }
        coverage_summary = {
            name: _summarize_service_levels(values) for name, values in coverage_rates.items()
        }
        difference_summary = {
            "quantile_minus_expected_shift": {
                "mean": round(sum(paired_quantile_minus_expected) / args.mc, 4),
                "p05": round(_percentile(sorted(paired_quantile_minus_expected), 5), 4),
                "p95": round(_percentile(sorted(paired_quantile_minus_expected), 95), 4),
                "mean_ci95_conditional_on_plan": _bootstrap_mean_interval(
                    paired_quantile_minus_expected, seed=bootstrap_seed + 10
                ),
            },
            "quantile_minus_hourly": {
                "mean": round(sum(paired_quantile_minus_hourly) / args.mc, 4),
                "p05": round(_percentile(sorted(paired_quantile_minus_hourly), 5), 4),
                "p95": round(_percentile(sorted(paired_quantile_minus_hourly), 95), 4),
                "mean_ci95_conditional_on_plan": _bootstrap_mean_interval(
                    paired_quantile_minus_hourly, seed=bootstrap_seed + 11
                ),
            },
        }
        report = {
            "staffing_mode": "quantile-shift",
            "planning": {
                "demand_model": "independent Poisson counts by hour",
                "scenarios": args.planning_mc,
                "seed": planning_seed,
                "coverage_quantile": args.coverage_quantile,
                "quantile_method": "higher",
                "hourly_target_volume": {
                    "min": int(np.min(quantile_volume)),
                    "mean": round(float(np.mean(quantile_volume)), 4),
                    "max": int(np.max(quantile_volume)),
                },
                "target_scope": "per-hour marginal demand, not a full-day service guarantee",
            },
            "validation": {
                "scenarios": args.mc,
                "seed_strategy": "independent NumPy SeedSequence child streams",
                "seed_ids": validation_seeds,
                "planning_validation_draws_disjoint": True,
            },
            "agent_hours": {
                "hourly": int(hourly_schedule["agents"].sum()),
                "expected_shift": expected_shift_opt["agent_hours"],
                "quantile_shift": quantile_shift_opt["agent_hours"],
            },
            "service_level": service_summary,
            "hourly_demand_coverage_rate": coverage_summary,
            "paired_service_level_difference": difference_summary,
            "optimizers": {
                "hourly": hourly_opt,
                "expected_shift": {
                    key: value for key, value in expected_shift_opt.items() if key != "shifts"
                },
                "quantile_shift": {
                    key: value for key, value in quantile_shift_opt.items() if key != "shifts"
                },
            },
        }
        plans = {
            "hourly": (hourly_schedule, hourly_opt),
            "expected_shift": (expected_shift_schedule, expected_shift_opt),
            "quantile_shift": (quantile_shift_schedule, quantile_shift_opt),
        }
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
        "demand_seed": demand_seed,
        "monte_carlo_runs": args.mc,
        "mode": args.mode,
        "planning_scenarios": args.planning_mc if args.mode == "quantile-shift" else None,
        "coverage_quantile": (args.coverage_quantile if args.mode == "quantile-shift" else None),
        "shift_lengths": list(args.shift_lengths) if args.mode != "hourly" else None,
        "max_agents_per_start": args.max_agents_per_start if args.mode != "hourly" else None,
        "agents_per_contact": DEFAULT_AGENTS_PER_CONTACT,
        "hourly_max_agents": 50,
        "hourly_cost_per_agent_hour": 35.0,
        "hourly_shortfall_cost_per_contact": 4.0,
        "shift_solver_time_limit_seconds": 30.0 if args.mode != "hourly" else None,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
