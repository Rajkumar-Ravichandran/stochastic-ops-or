"""CLI."""

from __future__ import annotations

import argparse
import json

from staffing.demand import generate_hourly_demand, simulate_realized
from staffing.optimize import simulate_service_level, solve_staffing


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stochastic staffing OR demo")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mc", type=int, default=200, help="Monte Carlo replications")
    args = parser.parse_args(argv)
    if args.mc <= 0:
        parser.error("--mc must be a positive integer")
    if args.days <= 0:
        parser.error("--days must be a positive integer")
    if args.seed < 0:
        parser.error("--seed must be a non-negative integer")

    demand = generate_hourly_demand(args.days, seed=args.seed)
    schedule, opt = solve_staffing(demand)
    levels = []
    for s in range(args.mc):
        realized = simulate_realized(demand, seed=args.seed + s + 1)
        levels.append(simulate_service_level(schedule, realized)["service_level"])
    report = {
        "optimizer": opt,
        "service_level_mean": round(sum(levels) / len(levels), 4),
        "service_level_p05": round(sorted(levels)[int(0.05 * len(levels))], 4),
        "agent_hours": int(schedule["agents"].sum()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
