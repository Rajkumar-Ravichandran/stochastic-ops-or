# Scenario-constrained shift planning

## Decision rule

For each day, the optimizer selects fixed-length shifts. It minimizes total
paid agent-hours. It uses shift count as a tie-breaker.

For each simulated planning path and hour, the required agent count is
`ceil(realized_volume * agents_per_contact)`. A path passes for a day when the
planned schedule is at or above that requirement in all but the configured
number of shortage hours. The optimizer limits failed paths to
`floor((1 - service_confidence) * planning_scenarios)` for each day.

The model uses sample-average approximation. It enforces this rule on the
provided finite scenario sample. The `service_confidence` value is a target for
that sample. It does not certify the probability of future service.

## Planning and validation

`sample_hourly_demand_scenarios` draws a matrix of independent Poisson counts
from each row's expected volume. The optimizer receives the full hourly paths.
This keeps the joint hourly pattern in each sampled day. The current generator
does not model correlation across hours or days.

The CLI creates separate NumPy `SeedSequence` streams for the expected-volume
curve, planning scenarios, and validation scenarios. It compares three plans
on the same validation paths:

- Hourly staffing optimized from expected demand
- Fixed shifts that cover expected demand
- Fixed shifts that satisfy the scenario constraint

The saved 99% case study can be reproduced with:

```bash
.venv/bin/python -m staffing.cli --mode scenario-shift --days 14 --seed 0 \
  --shift-lengths 4,6,8 --planning-mc 1000 --service-confidence 0.99 \
  --max-shortage-hours-per-day 1 --mc 1000
```

Use `--service-confidence 0.98` to reproduce the paired 98% sensitivity run.

The report includes contact-weighted service, daily capacity-compliance rates,
Wilson intervals for the compliance rates, and paired bootstrap intervals for
mean service differences. The bootstrap intervals condition on the fitted
plans. They do not account for planning-sample variation.

## Interpretation and limits

A shortage hour is a conservative whole-agent check. It means the schedule has
fewer agents than `ceil(realized_volume * agents_per_contact)`. It is separate
from contact-weighted service level. A day can pass the configured shortage
rule while still having a small amount of unserved contact volume in an allowed
shortage hour.

The demand is synthetic. The model assumes independent Poisson hourly demand
and a fixed contacts-per-agent ratio. It does not include forecast error,
correlated demand, queue carryover, service-time distributions, skill groups,
breaks, availability, or schedule recourse. A real staffing decision needs
calibrated demand data and operational constraints. The results in this project
are for method comparison and learning.
