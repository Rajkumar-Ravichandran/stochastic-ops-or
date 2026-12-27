# Shift-aware staffing model

## Decision

Choose how many workers start each allowed fixed-length shift on each day.
Every hour must have enough scheduled workers to cover the expected volume.
The model first minimizes paid agent-hours. It then minimizes the number of
shifts among solutions with the same paid hours.

Install and run the optional solver:

```bash
pip install -e ".[dev,ortools]"
staffing --mode compare --days 14 --seed 0 --mc 200 --shift-lengths 4,6,8 \
  --schedule-out output/staffing-plan.json
```

Compare mode evaluates the hourly baseline and shift plan on the same seeded
realized-demand replications. The CLI reports both plans' agent-hours and
service-level summaries, plus paired shift-minus-hourly differences. The
optional JSON schedule file records hourly coverage and selected shifts.
Without compare mode, the CLI reports only the selected plan.

To plan shifts from an empirical per-hour demand quantile and compare the
result with both baselines, use:

```bash
staffing --mode quantile-shift --days 14 --seed 0 --planning-mc 1000 \
  --coverage-quantile 0.95 --mc 200 --shift-lengths 4,6,8
```

The optimizer uses the planning scenarios only. Validation uses later seeds.
All plans see the same validation demand in each replication. The output
includes contact-weighted service, equal-weighted hourly demand coverage, and
paired service differences. Conditional bootstrap intervals quantify
uncertainty in the mean across these validation replications for the one fitted
plan. They do not include variation from the finite planning sample.

The shift report includes total paid agent-hours, shift count, CP-SAT status,
and a Monte Carlo service-level summary.
`optimality_proven` is true only when CP-SAT returns `OPTIMAL`. A `FEASIBLE`
status means the solver found a schedule but did not prove it is best within
the configured 30-second limit.

## Model contract

- Each `day` is solved independently. No shift can cross a day boundary.
- Each row represents one hour. If `hour` is present, values must be unique and
  consecutive within each day. Otherwise, input row order defines time.
- A shift has an allowed length from `shift_lengths` and starts at any row
  where its full length fits in that day.
- Every hour must have at least
  `ceil(expected_volume * agents_per_contact)` workers on shift.
- Across all shift lengths, at most `max_agents_per_start` workers can start
  in the same hour.
- The objective minimizes total paid worker-hours, then total workers
  assigned to shifts.
- The solver uses one search worker and a fixed seed for repeatable runs.

The shift model does not use the hourly baseline's shortfall penalty. It
requires full coverage of expected volume. When the shift options and agent
cap cannot meet that requirement, it raises an infeasibility error.
In quantile-shift mode, the volume passed to the shift optimizer is the
estimated integer quantile target for each hour. The schedule output also
preserves the original mean and names the target as `coverage_target_volume`.

## Evaluation and limits

The existing Poisson simulation evaluates hourly coverage from the shift
schedule. It reports the same contact-weighted service-level statistic as the
hourly baseline. This is a comparison under the declared synthetic demand and
fixed capacity ratio. It is not a wait-time or queueing model.

The model does not assign named employees. It does not enforce employee
availability, rest rules, breaks, skills, shift preferences, pay premiums,
overtime, or scheduling across midnight. Its rounded whole-agent requirement
can create excess capacity near a rounding boundary. The result is a teaching
example, not a production staffing recommendation.

The quantile mode assumes independent Poisson demand and fixed rates. It does
not include rate estimation error, forecast uncertainty, correlated peaks, or
re-optimization after demand changes. A per-hour 95th-percentile target is not
a 95% full-day service guarantee.
