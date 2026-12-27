# stochastic-ops-or

An offline staffing optimization example. It compares hourly agent counts and
fixed-length shift coverage from expected demand, then measures service level
under simulated Poisson demand.
The model is designed for learning and analysis, not for production staffing.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check && make demo
```

The report compares agent cost and expected shortfall with the mean and fifth
percentile service level from repeated simulations. The fifth percentile is a
simulation summary, not a confidence bound.

The hourly optimizer remains the default. An optional shift-based mode uses
OR-Tools CP-SAT to cover expected hourly staffing needs with fixed-length
shifts. It minimizes paid agent-hours, then the number of shifts. Each day is
solved separately, and shifts cannot cross day boundaries:

```bash
pip install -e ".[dev,ortools]"
staffing --mode compare --shift-lengths 4,6,8 --days 14 --mc 200 \
  --schedule-out output/staffing-plan.json
```

Compare mode evaluates both plans on the same seeded Monte Carlo demand
replications. Its report includes paired shift-minus-hourly service-level
differences. The optional schedule file stores hourly coverage and the shift
assignments for review.

The shift model rounds each hour's expected volume up to a whole-agent
requirement. It requires full expected-demand coverage. The agent cap applies
to the total number of workers who start in each hour across all allowed shift
lengths. If this cap makes coverage impossible, the solver reports
infeasibility. The simulator still tests the schedule against Poisson demand.
This adds shift continuity to the example.
It does not assign named employees or model availability, breaks, rest rules,
pay premiums, queue carryover, or service-time distributions. See
[shift-aware staffing](docs/shift-aware-staffing.md) for the model contract and
limits. The [seeded comparison report](reports/shift-comparison-seed0-200.json)
records one synthetic 14-day run.

## Quantile-based shift planning

The `quantile-shift` mode estimates an empirical demand quantile for each hour
from independent Poisson planning draws. CP-SAT then builds fixed-length shifts
to cover those hourly targets. It evaluates the plan and both baselines on a
separate set of seeded validation draws:

```bash
staffing --mode quantile-shift --days 14 --seed 0 --planning-mc 1000 \
  --coverage-quantile 0.95 --mc 200 --shift-lengths 4,6,8 \
  --schedule-out output/quantile-plan.json
```

The quantile is a marginal target for each hour. A 95th-percentile target for
each hour does not give a 95% guarantee for the full day. The report separates
contact-weighted service level from the share of hours where planned capacity
covers all realized demand. It also reports paired service-level differences
and bootstrap intervals for mean service conditional on the fitted plan. They
describe validation Monte Carlo uncertainty. They exclude variation from the
finite planning sample and uncertainty in a real forecast.

The saved [quantile-shift report](reports/quantile-shift-seed0-200.json) uses
synthetic demand, 1,000 planning draws, and 200 validation draws. In that run,
quantile shifts used 1,772 agent-hours and had mean simulated contact-weighted
service of 0.9993. Expected-demand shifts used 1,468 hours and had mean service
of 0.9830. This result does not establish performance for a real operation.

The demand is synthetic. Neither plan models queue carryover, service times,
shrinkage, or skill groups. Review [PLAN.md](PLAN.md) and
[CASE_STUDY.md](CASE_STUDY.md) for the method and its limits.
