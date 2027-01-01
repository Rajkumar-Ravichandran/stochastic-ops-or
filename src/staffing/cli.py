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
    sample_hourly_demand_scenarios,
    sample_paired_hourly_demand_scenarios,
    simulate_realized,
)
from staffing.erlang_a import minimum_agents_for_abandonment
from staffing.erlang_c import erlang_c_sensitivity, minimum_agents_for_service_level
from staffing.optimize import (
    DEFAULT_AGENTS_PER_CONTACT,
    simulate_service_level,
    solve_staffing,
)
from staffing.shift_optimize import solve_chance_constrained_shift_staffing, solve_shift_staffing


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


def _parse_daily_intensity_cv(value: str) -> float:
    try:
        coefficient = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("daily intensity CV must be a number") from exc
    if not math.isfinite(coefficient) or coefficient < 0:
        raise argparse.ArgumentTypeError("daily intensity CV must be finite and non-negative")
    if coefficient > 0:
        variance = coefficient * coefficient
        shape = 1.0 / variance
        if not math.isfinite(variance) or variance == 0 or not math.isfinite(shape) or shape == 0:
            raise argparse.ArgumentTypeError("daily intensity CV is outside the supported range")
    return coefficient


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


def _daily_capacity_compliance_by_day(
    schedule,
    realized,
    *,
    max_shortage_hours_per_day: int,
    agents_per_contact: float = DEFAULT_AGENTS_PER_CONTACT,
) -> list[tuple[object, bool]]:
    required_agents = np.ceil(
        realized["realized_volume"].to_numpy(dtype=float) * agents_per_contact
    )
    under_capacity = schedule["agents"].to_numpy(dtype=int) < required_agents
    if "day" in schedule:
        day_groups = schedule.groupby("day", sort=False, dropna=False).indices.items()
    else:
        day_groups = [(0, np.arange(len(schedule), dtype=int))]
    return [
        (
            day.item() if isinstance(day, np.generic) else day,
            int(under_capacity[np.asarray(positions, dtype=int)].sum())
            <= max_shortage_hours_per_day,
        )
        for day, positions in day_groups
    ]


def _evaluate_scenario_validation(
    demand,
    schedules,
    *,
    validation_seeds: list[int],
    daily_intensity_cv: float,
    planning_daily_intensity_cv: float,
    planning_compliance_by_day: dict[object, float],
    max_shortage_hours_per_day: int,
    bootstrap_seed: int,
    realized_samples: np.ndarray | None = None,
) -> dict:
    service_levels = {name: [] for name in schedules}
    compliance = {name: [] for name in schedules}
    compliance_by_day = {name: {} for name in schedules}
    paired_scenario_minus_expected = []
    paired_scenario_minus_hourly = []
    if realized_samples is not None and realized_samples.shape != (
        len(validation_seeds),
        len(demand),
    ):
        raise ValueError("paired validation samples do not match the demand and seed counts")
    for scenario_index, validation_seed in enumerate(validation_seeds):
        if realized_samples is None:
            realized = simulate_realized(
                demand,
                seed=validation_seed,
                daily_intensity_cv=daily_intensity_cv,
            )
        else:
            realized = demand.copy()
            realized["realized_volume"] = realized_samples[scenario_index]
        for name, schedule in schedules.items():
            service_levels[name].append(simulate_service_level(schedule, realized)["service_level"])
            day_results = _daily_capacity_compliance_by_day(
                schedule,
                realized,
                max_shortage_hours_per_day=max_shortage_hours_per_day,
            )
            for day, passed in day_results:
                compliance[name].append(passed)
                compliance_by_day[name].setdefault(day, []).append(passed)
        paired_scenario_minus_expected.append(
            service_levels["scenario_shift"][-1] - service_levels["expected_shift"][-1]
        )
        paired_scenario_minus_hourly.append(
            service_levels["scenario_shift"][-1] - service_levels["hourly"][-1]
        )

    service_summary = {
        name: {
            **_summarize_service_levels(values),
            "mean_ci95_conditional_on_plan": _bootstrap_mean_interval(
                values, seed=bootstrap_seed + offset
            ),
        }
        for offset, (name, values) in enumerate(service_levels.items())
    }
    validation_by_day = {}
    for name, day_results in compliance_by_day.items():
        summaries = []
        for day, outcomes in day_results.items():
            summary = {"day": day, **_summarize_binary_outcomes(outcomes)}
            if name == "scenario_shift":
                training_rate = planning_compliance_by_day[day]
                summary["training_compliance_rate"] = training_rate
                summary["validation_minus_training_percentage_points"] = round(
                    (sum(outcomes) / len(outcomes) - training_rate) * 100, 2
                )
            summaries.append(summary)
        validation_by_day[name] = summaries
    matched_model = daily_intensity_cv == planning_daily_intensity_cv
    return {
        "demand_model": (
            "independent Poisson counts by hour"
            if daily_intensity_cv == 0
            else "Gamma-Poisson counts with shared daily intensity"
        ),
        "daily_intensity_cv": daily_intensity_cv,
        "demand_model_matches_planning": matched_model,
        "training_validation_difference_interpretation": (
            "matched demand model; difference includes finite-sample variation in planning and validation"
            if matched_model
            else "different daily-intensity CV; difference includes model shift and finite-sample variation in planning and validation"
        ),
        "daily_capacity_compliance": {
            name: _summarize_binary_outcomes(values) for name, values in compliance.items()
        },
        "daily_capacity_compliance_by_day": validation_by_day,
        "service_level": service_summary,
        "_scenario_service_levels": service_levels,
        "paired_service_level_difference": {
            "scenario_minus_expected_shift": {
                "mean": round(sum(paired_scenario_minus_expected) / len(validation_seeds), 4),
                "mean_ci95_conditional_on_plan": _bootstrap_mean_interval(
                    paired_scenario_minus_expected, seed=bootstrap_seed + 10
                ),
            },
            "scenario_minus_hourly": {
                "mean": round(sum(paired_scenario_minus_hourly) / len(validation_seeds), 4),
                "mean_ci95_conditional_on_plan": _bootstrap_mean_interval(
                    paired_scenario_minus_hourly, seed=bootstrap_seed + 11
                ),
            },
        },
    }


def _summarize_binary_outcomes(values: list[bool]) -> dict[str, float | int]:
    successes = sum(values)
    trials = len(values)
    if trials == 0:
        raise ValueError("at least one binary outcome is required")
    rate = successes / trials
    z = 1.96
    denominator = 1 + z * z / trials
    center = (rate + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / denominator
    return {
        "passes": successes,
        "trials": trials,
        "rate": round(rate, 4),
        "wilson_95": {
            "low": round(max(0.0, center - radius), 4),
            "high": round(min(1.0, center + radius), 4),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stochastic staffing OR demo")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mc", type=int, default=200, help="Monte Carlo replications")
    parser.add_argument(
        "--mode",
        choices=(
            "hourly",
            "shift",
            "compare",
            "quantile-shift",
            "scenario-shift",
            "erlang-c",
            "erlang-a",
        ),
        default="hourly",
        help=(
            "hourly, expected shift, paired comparison, marginal quantile shift, "
            "scenario-constrained shift, or Erlang C queue baseline"
        ),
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
        "--service-confidence",
        type=float,
        default=0.95,
        help="planning-sample pass-rate target for --mode scenario-shift (0, 1]",
    )
    parser.add_argument(
        "--max-shortage-hours-per-day",
        type=int,
        default=1,
        help="maximum under-capacity hours in a passing scenario day",
    )
    parser.add_argument(
        "--daily-intensity-cv",
        type=_parse_daily_intensity_cv,
        default=0.0,
        help=(
            "coefficient of variation for a shared daily demand multiplier in scenario-shift; "
            "0 keeps hourly Poisson draws independent"
        ),
    )
    parser.add_argument(
        "--validation-daily-intensity-cv",
        type=_parse_daily_intensity_cv,
        action="append",
        default=None,
        help=(
            "validation-only coefficient for the shared daily demand multiplier; may be "
            "repeated to evaluate a sensitivity grid using one fitted plan; defaults to "
            "--daily-intensity-cv"
        ),
    )
    parser.add_argument(
        "--schedule-out",
        type=Path,
        help="optional JSON file for hourly coverage and chosen shift assignments",
    )
    parser.add_argument(
        "--calls-per-interval",
        type=float,
        default=100.0,
        help="expected contacts offered during an Erlang C interval",
    )
    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=30.0,
        help="duration of the Erlang C interval in minutes",
    )
    parser.add_argument(
        "--aht-seconds",
        type=float,
        default=180.0,
        help="mean service time per contact in seconds",
    )
    parser.add_argument(
        "--target-wait-seconds",
        type=float,
        default=20.0,
        help="service-level wait threshold in seconds",
    )
    parser.add_argument(
        "--target-service-level",
        type=float,
        default=0.80,
        help="minimum fraction of contacts served within the wait threshold",
    )
    parser.add_argument(
        "--max-occupancy",
        type=float,
        default=0.85,
        help="maximum offered-load-to-agent ratio, from 0 through less than 1",
    )
    parser.add_argument(
        "--max-agents",
        type=int,
        default=500,
        help="largest staffing level to search in Erlang C mode",
    )
    parser.add_argument(
        "--patience-seconds",
        type=float,
        default=180.0,
        help="mean exponential caller patience for --mode erlang-a",
    )
    parser.add_argument(
        "--target-abandonment",
        type=float,
        default=0.05,
        help="maximum predicted abandonment probability for --mode erlang-a",
    )
    parser.add_argument(
        "--sensitivity-pct",
        type=float,
        help=(
            "optional symmetric percent change for a 3x3 Erlang C sensitivity grid over call "
            "volume and average handle time"
        ),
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
    if args.sensitivity_pct is not None and args.mode != "erlang-c":
        parser.error("--sensitivity-pct can only be used with --mode erlang-c")
    if args.mode == "erlang-c":
        if args.schedule_out is not None:
            parser.error("--schedule-out is not supported with --mode erlang-c")
        if args.sensitivity_pct is not None and (
            not math.isfinite(args.sensitivity_pct) or not 0 < args.sensitivity_pct < 100
        ):
            parser.error("--sensitivity-pct must be finite and in the range (0, 100)")
        try:
            if args.sensitivity_pct is None:
                staffing = minimum_agents_for_service_level(
                    args.calls_per_interval,
                    args.interval_minutes * 60,
                    args.aht_seconds,
                    args.target_wait_seconds,
                    args.target_service_level,
                    max_occupancy=args.max_occupancy,
                    max_agents=args.max_agents,
                )
                sensitivity = None
            else:
                delta = args.sensitivity_pct / 100
                sensitivity = erlang_c_sensitivity(
                    args.calls_per_interval,
                    args.interval_minutes * 60,
                    args.aht_seconds,
                    args.target_wait_seconds,
                    args.target_service_level,
                    volume_multipliers=(1 - delta, 1.0, 1 + delta),
                    aht_multipliers=(1 - delta, 1.0, 1 + delta),
                    max_occupancy=args.max_occupancy,
                    max_agents=args.max_agents,
                )
                staffing = sensitivity["baseline"]
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
        report = {
            "staffing_mode": "erlang-c",
            "queue_model": "stationary M/M/c Erlang C",
            "inputs": {
                "calls_per_interval": args.calls_per_interval,
                "interval_minutes": args.interval_minutes,
                "aht_seconds": args.aht_seconds,
                "target_wait_seconds": args.target_wait_seconds,
                "target_service_level": args.target_service_level,
                "max_occupancy": args.max_occupancy,
                "max_agents": args.max_agents,
            },
            "staffing": staffing,
            "assumptions": [
                "Poisson arrivals at a constant rate within the interval",
                "exponential service times with the supplied average handle time",
                "one shared FIFO queue, no abandonment, and a steady-state interval",
                "no queue carryover, breaks, shrinkage, skills, or forecast error",
            ],
            "interpretation": (
                "analytic per-interval estimate; this is not a simulation or a future-service guarantee"
            ),
        }
        if sensitivity is not None:
            report["sensitivity"] = {
                "percent_each_input": args.sensitivity_pct,
                **{key: value for key, value in sensitivity.items() if key != "baseline"},
            }
        print(json.dumps(report, indent=2))
        return
    if args.mode == "erlang-a":
        if args.schedule_out is not None:
            parser.error("--schedule-out is not supported with --mode erlang-a")
        try:
            staffing = minimum_agents_for_abandonment(
                args.calls_per_interval,
                args.interval_minutes * 60,
                args.aht_seconds,
                args.patience_seconds,
                args.target_abandonment,
                max_occupancy=args.max_occupancy,
                max_agents=args.max_agents,
            )
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
        print(
            json.dumps(
                {
                    "staffing_mode": "erlang-a",
                    "queue_model": "stationary M/M/c+M Erlang A",
                    "inputs": {
                        "calls_per_interval": args.calls_per_interval,
                        "interval_minutes": args.interval_minutes,
                        "aht_seconds": args.aht_seconds,
                        "patience_seconds": args.patience_seconds,
                        "target_abandonment": args.target_abandonment,
                        "max_occupancy": args.max_occupancy,
                        "max_agents": args.max_agents,
                    },
                    "staffing": staffing,
                    "assumptions": [
                        "Poisson arrivals at a constant rate within the interval",
                        "exponential service times and independent exponential caller patience",
                        "one shared queue; each waiting caller may abandon independently",
                        "stationary interval with no queue carryover, breaks, shrinkage, skills, or forecast error",
                    ],
                    "interpretation": "analytic steady-state estimate; not a simulation or a future-service guarantee",
                },
                indent=2,
            )
        )
        return
    if not math.isfinite(args.daily_intensity_cv) or args.daily_intensity_cv < 0:
        parser.error("--daily-intensity-cv must be finite and non-negative")
    if args.mode != "scenario-shift" and args.daily_intensity_cv != 0:
        parser.error("--daily-intensity-cv can only be used with --mode scenario-shift")
    if args.validation_daily_intensity_cv is not None:
        if args.mode != "scenario-shift":
            parser.error(
                "--validation-daily-intensity-cv can only be used with --mode scenario-shift"
            )
        if len(set(args.validation_daily_intensity_cv)) != len(args.validation_daily_intensity_cv):
            parser.error("--validation-daily-intensity-cv values must be unique")
    if args.mode in ("quantile-shift", "scenario-shift"):
        if args.mc < 2:
            parser.error("--mc must be at least 2 for planning-mode validation")
        if args.planning_mc <= 0:
            parser.error("--planning-mc must be a positive integer")
    if args.mode == "quantile-shift" and (
        not math.isfinite(args.coverage_quantile) or not 0 < args.coverage_quantile <= 1
    ):
        parser.error("--coverage-quantile must be finite and in the range (0, 1]")
    if args.mode == "scenario-shift":
        if not math.isfinite(args.service_confidence) or not 0 < args.service_confidence <= 1:
            parser.error("--service-confidence must be finite and in the range (0, 1]")
        if args.max_shortage_hours_per_day < 0:
            parser.error("--max-shortage-hours-per-day must be non-negative")

    demand_seed = args.seed
    planning_seed = None
    validation_seeds = None
    if args.mode in ("quantile-shift", "scenario-shift"):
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
    elif args.mode == "scenario-shift":
        planning_scenarios = sample_hourly_demand_scenarios(
            demand,
            scenarios=args.planning_mc,
            seed=planning_seed,
            daily_intensity_cv=args.daily_intensity_cv,
        )
        hourly_schedule, hourly_opt = solve_staffing(demand)
        expected_shift_schedule, expected_shift_opt = solve_shift_staffing(
            demand,
            shift_lengths=args.shift_lengths,
            max_agents_per_start=args.max_agents_per_start,
        )
        scenario_schedule, scenario_opt = solve_chance_constrained_shift_staffing(
            demand,
            planning_scenarios,
            service_confidence=args.service_confidence,
            max_shortage_hours_per_day=args.max_shortage_hours_per_day,
            shift_lengths=args.shift_lengths,
            max_agents_per_start=args.max_agents_per_start,
        )
        assert planning_seed is not None
        assert validation_seeds is not None
        schedules = {
            "hourly": hourly_schedule,
            "expected_shift": expected_shift_schedule,
            "scenario_shift": scenario_schedule,
        }
        bootstrap_seed = int(
            np.random.SeedSequence([args.seed, args.mc, args.planning_mc]).generate_state(
                1, dtype=np.uint32
            )[0]
        )
        scenario_training_by_day = {
            result["day"]: result["compliance_rate"]
            for result in scenario_opt["scenario_chance_constraint"]["training_results_by_day"]
        }
        validation_cv_values = (
            args.validation_daily_intensity_cv
            if args.validation_daily_intensity_cv is not None
            else [args.daily_intensity_cv]
        )
        paired_validation_draws = len(validation_cv_values) > 1
        paired_samples = (
            sample_paired_hourly_demand_scenarios(
                demand,
                scenario_seeds=validation_seeds,
                daily_intensity_cvs=validation_cv_values,
            )
            if paired_validation_draws
            else None
        )
        validation_sensitivity = [
            _evaluate_scenario_validation(
                demand,
                schedules,
                validation_seeds=validation_seeds,
                daily_intensity_cv=cv,
                planning_daily_intensity_cv=args.daily_intensity_cv,
                planning_compliance_by_day=scenario_training_by_day,
                max_shortage_hours_per_day=args.max_shortage_hours_per_day,
                bootstrap_seed=bootstrap_seed,
                realized_samples=(paired_samples[cv] if paired_samples is not None else None),
            )
            for cv in validation_cv_values
        ]
        primary_scenario_service = validation_sensitivity[0]["_scenario_service_levels"]
        for cv_index, result in enumerate(validation_sensitivity):
            current_scenario_service = result.pop("_scenario_service_levels")
            plan_differences = {}
            for plan_index, plan_name in enumerate(schedules):
                differences = [
                    current - primary
                    for current, primary in zip(
                        current_scenario_service[plan_name],
                        primary_scenario_service[plan_name],
                        strict=True,
                    )
                ]
                plan_differences[plan_name] = {
                    "mean": round(float(np.mean(differences)), 4),
                    "mean_ci95_conditional_on_plan": _bootstrap_mean_interval(
                        differences,
                        seed=bootstrap_seed + 100 + cv_index * len(schedules) + plan_index,
                    ),
                }
            if paired_validation_draws:
                result["paired_service_level_difference_from_primary"] = {
                    "baseline_daily_intensity_cv": validation_cv_values[0],
                    "random_paths_paired": True,
                    "plans": plan_differences,
                }
        primary_validation = validation_sensitivity[0]
        report = {
            "staffing_mode": "scenario-shift",
            "planning": {
                "demand_model": (
                    "independent Poisson counts by hour"
                    if args.daily_intensity_cv == 0
                    else "Gamma-Poisson counts with shared daily intensity"
                ),
                "daily_intensity_cv": args.daily_intensity_cv,
                "scenarios": args.planning_mc,
                "seed": planning_seed,
                "confidence_target": args.service_confidence,
                "max_shortage_hours_per_day": args.max_shortage_hours_per_day,
                "constraint_scope": "per day, on the finite planning sample",
                "out_of_sample_guarantee": False,
            },
            "validation": {
                "validation_draws_paired_across_cv_values": paired_validation_draws,
                "cross_cv_difference_inference": (
                    "paired bootstrap by shared inverse-CDF scenario paths, conditional on each fixed plan"
                    if paired_validation_draws
                    else "not applicable; only one validation CV was evaluated"
                ),
                "scenarios": args.mc,
                "seed_strategy": (
                    "per-scenario validation SeedSequence child streams; shared Gamma-intensity and conditional-Poisson uniforms across CV values"
                    if paired_validation_draws
                    else "independent NumPy SeedSequence child streams"
                ),
                "seed_ids": validation_seeds,
                "planning_validation_draws_disjoint": True,
                "plans_fit_once_for_all_cv_values": True,
                "primary_daily_intensity_cv": primary_validation["daily_intensity_cv"],
                "demand_model": primary_validation["demand_model"],
                "daily_intensity_cv": primary_validation["daily_intensity_cv"],
                "demand_model_matches_planning": primary_validation[
                    "demand_model_matches_planning"
                ],
                "training_validation_difference_interpretation": primary_validation[
                    "training_validation_difference_interpretation"
                ],
                "daily_capacity_compliance": primary_validation["daily_capacity_compliance"],
                "daily_capacity_compliance_by_day": primary_validation[
                    "daily_capacity_compliance_by_day"
                ],
                "sensitivity": validation_sensitivity,
            },
            "agent_hours": {
                "hourly": int(hourly_schedule["agents"].sum()),
                "expected_shift": expected_shift_opt["agent_hours"],
                "scenario_shift": scenario_opt["agent_hours"],
            },
            "service_level": primary_validation["service_level"],
            "paired_service_level_difference": primary_validation[
                "paired_service_level_difference"
            ],
            "optimizers": {
                "hourly": hourly_opt,
                "expected_shift": {
                    key: value for key, value in expected_shift_opt.items() if key != "shifts"
                },
                "scenario_shift": {
                    key: value for key, value in scenario_opt.items() if key != "shifts"
                },
            },
        }
        plans = {
            "hourly": (hourly_schedule, hourly_opt),
            "expected_shift": (expected_shift_schedule, expected_shift_opt),
            "scenario_shift": (scenario_schedule, scenario_opt),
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
        **(
            {
                "scenario_planning_scenarios": args.planning_mc,
                "service_confidence": args.service_confidence,
                "max_shortage_hours_per_day": args.max_shortage_hours_per_day,
                "daily_intensity_cv": args.daily_intensity_cv,
                "validation_daily_intensity_cv": validation_cv_values,
            }
            if args.mode == "scenario-shift"
            else {}
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
