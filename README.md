# stochastic-ops-or

An offline staffing optimization example. It compares hourly agent counts and
fixed-length shift coverage from expected demand, then measures service level
under simulated Poisson demand.
The model is designed for learning and analysis, not for production staffing.
Requires Python 3.14 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check && make demo
```

The report compares agent cost and expected shortfall with the mean and fifth
percentile service level from repeated simulations. The fifth percentile is a
simulation summary, not a confidence bound.

Scenario mode reports capacity compliance for each simulated day, as well as
the pooled rate. It also shows the planning-sample compliance rate and the
validation-minus-training difference for each day. This makes day-level
generalization gaps visible. Wilson intervals describe validation sampling
uncertainty; they do not provide an operational service guarantee.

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

## Scenario-constrained shift planning

The `scenario-shift` mode uses complete simulated demand paths to select shifts.
It limits the share of planning paths that can exceed a chosen number of
under-capacity hours within each day. This gives a joint daily constraint. The
quantile mode sets a separate target for each hour.

```bash
staffing --mode scenario-shift --days 14 --seed 0 --planning-mc 200 \
  --service-confidence 0.95 --max-shortage-hours-per-day 1 \
  --mc 200 --shift-lengths 4,6,8 \
  --schedule-out output/scenario-plan.json
```

The optimizer minimizes paid shift-hours, then shift count. For each day, it
permits at most `floor((1 - service-confidence) * planning scenarios)` training
paths to exceed the allowed shortage hours. A shortage hour means the planned
agent count is below `ceil(realized volume * agents_per_contact)`. The
validation paths use independent random streams. The report gives validation
daily-compliance rates with Wilson intervals, service-level summaries, and
paired comparisons with hourly and expected-demand shift plans.

The confidence setting applies to the finite planning sample. It is not a
probability guarantee for future demand. By default, the demand model uses
independent Poisson hourly counts. For sensitivity analysis, set
`--daily-intensity-cv` to a positive value to share a mean-one Gamma demand
multiplier across hours in each day. This keeps hourly expected demand fixed
while adding within-day correlation. The coefficient is an uncalibrated user
assumption. Set `--validation-daily-intensity-cv` to test a different
within-day correlation in validation while keeping the planning sample and
schedule fixed. If omitted, validation uses the planning value. The report
records both values and states when the training-validation difference also
reflects a demand-model shift. A multi-value sensitivity grid uses common
inverse-CDF quantiles to pair demand paths across CV values and reports paired
bootstrap intervals. This is a sensitivity test, not a forecast or
future-service guarantee. The model still does not include forecast error,
queue carryover, service times, staff availability, or operational recourse.

Repeat the validation option to compare several assumptions against one fitted
schedule:

```bash
staffing --mode scenario-shift --days 14 --seed 0 --planning-mc 1000 \
  --service-confidence 0.95 --max-shortage-hours-per-day 1 \
  --daily-intensity-cv 0.35 \
  --validation-daily-intensity-cv 0.0 \
  --validation-daily-intensity-cv 0.35 \
  --validation-daily-intensity-cv 0.70 --mc 500 --shift-lengths 4,6,8
```

Each result is in `validation.sensitivity`. The main validation summary uses
the first value. The plan is fitted once for the full grid.

When the grid has more than one CV, the sampler uses common inverse-CDF
quantiles for the shared Gamma daily intensity and conditional Poisson counts.
This pairs each scenario across CV values without changing each model's
marginal distribution. The report gives paired bootstrap intervals for each
plan's service-level difference from the first CV. The intervals condition on
the fixed plan and synthetic model. A one-CV run keeps the independent
SeedSequence validation draws.

See the measured [paired validation correlation sensitivity grid](CASE_STUDY.md#paired-validation-correlation-sensitivity-grid)
for a seeded run and its limits.

The optimizer section reports the CP-SAT status, proof flag, and solve time.
Scenario mode also reports each day's composite objective bound and gap.
`FEASIBLE` means CP-SAT found a valid schedule but did not prove optimality.
The composite objective prioritizes agent-hours, then shift count. Its gap is
in weighted objective units, not agent-hours. Solve time varies between runs
and machines.
See [scenario-constrained staffing](docs/scenario-chance-constrained-staffing.md)
for the exact constraint and interpretation.

## Erlang C queue baseline

The `erlang-c` mode gives a steady-state queueing estimate for one interval. It finds the
smallest whole-agent count that meets both a service-level target and an occupancy cap:

```bash
staffing --mode erlang-c --calls-per-interval 100 --interval-minutes 30 \
  --aht-seconds 180 --target-wait-seconds 20 \
  --target-service-level 0.80 --max-occupancy 0.85
```

Add a deterministic sensitivity grid for call volume and average handle time with
`--sensitivity-pct 10`. This checks each input at -10%, baseline, and +10%, then reports
all nine combinations, the staffing change from baseline, and whether each case meets both
targets. These cases have no assigned probabilities and do not form a forecast interval. Cases
that exceed `--max-agents` stay in the report as infeasible; when the queue is stable at the cap,
the report also includes metrics at that cap. The grid still evaluates lower-load cases when the
baseline exceeds the cap. A scaled input outside the finite numeric range is reported as
unrepresentable and is not labeled feasible or infeasible. If the baseline cannot meet both
targets within the cap, its staffing value and staffing deltas are null; the grid still reports
each scenario that can be evaluated.

The report includes offered load, occupancy, the probability that an arriving contact waits,
and the probability that service starts within the wait threshold. This is an analytic
M/M/c estimate. It assumes Poisson arrivals, exponential service times, one shared FIFO
queue, no abandonment, and a stationary interval. It does not model queue carryover, breaks,
shrinkage, skill groups, or forecast error. It is a separate queueing baseline; it does not
replace the simulation or shift-planning modes and is not a service guarantee.

For offered load `A`, `c` agents, average handle time `H`, and wait threshold `T`, the
service-level estimate is `1 - P(wait) * exp(-(c - A) * T / H)`, where `P(wait)` is the
Erlang C delay probability. See the [WFM Labs Erlang C model](https://wiki.wfmlabs.org/wiki/Erlang_C)
for the queue assumptions and limitations.

## Erlang A queue baseline with caller abandonment

Use `erlang-a` when callers can abandon while they wait. The model uses a
stationary M/M/c+M birth-death queue. It searches for the smallest agent count
that meets both the abandonment limit and the occupancy cap:

```bash
staffing --mode erlang-a --calls-per-interval 100 --interval-minutes 30 \
  --aht-seconds 180 --patience-seconds 120 \
  --target-abandonment 0.05 --max-occupancy 0.85
```

The report includes the probability of waiting, predicted abandonment,
occupancy, mean queue length, and mean time in queue. Waiting callers have
independent exponential patience with the supplied mean. Arrivals are Poisson,
service times are exponential, and all agents share one queue. The stationary
state probabilities use a log-space recurrence and stop when a geometric bound
on omitted tail mass is below `1e-13`. This is a steady-state estimate. It does
not model time-varying arrivals, other patience distributions, queue carryover,
breaks, shrinkage, skills, or forecast error. It is not a service guarantee.
Erlang A is separate from the shift simulation and does not validate those plans.
