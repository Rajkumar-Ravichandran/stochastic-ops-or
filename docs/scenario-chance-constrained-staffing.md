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

`sample_hourly_demand_scenarios` draws a matrix of Poisson counts from each
row's expected volume. The default `--daily-intensity-cv 0` keeps hourly draws
independent. A positive value enables an optional Gamma-Poisson sensitivity
model. For each day, the model draws one multiplier
`Lambda_d ~ Gamma(shape=1/CV^2, scale=CV^2)`. It then draws hourly volume as
`Y_dh | Lambda_d ~ Poisson(expected_dh * Lambda_d)`. This keeps each hour's
unconditional expected count unchanged and gives hours on the same day positive
covariance `CV^2 * expected_dh * expected_dk`. The daily multipliers are
independent across days. Each hour's marginal distribution is negative
binomial with variance `expected_dh + CV^2 * expected_dh^2`.

The coefficient of variation is a user-selected assumption. This project has
no observed data to calibrate it. Use the model for sensitivity analysis, not
as evidence that real demand has this correlation.

Planning and validation can use different daily intensity coefficients. For
example, train with `--daily-intensity-cv 0.35` and validate with
`--validation-daily-intensity-cv 0.70`. The validation override changes only
the validation demand draws. It does not change the planning scenarios, their
seed, the selected schedule, or the optimizer inputs. If the coefficients
differ, the training-validation gap includes both sampling variation and
model shift. The CV settings do not use common random numbers, so a difference
between two settings is a distribution sensitivity result, not a paired
scenario-by-scenario effect. When one command evaluates more than one CV, it
uses common Gamma and Poisson quantiles across the CV values. This gives each
condition the specified marginal distribution and pairs the scenario paths.
The report includes paired bootstrap intervals for service-level differences
from the first CV. These intervals condition on the one fitted plan and the
chosen synthetic demand model. With one CV, the CLI keeps the independent
SeedSequence validation draws and does not report a cross-CV interval. The
report records the random-coupling method and seed. Neither CV value is
calibrated from real demand.
Repeat `--validation-daily-intensity-cv` to evaluate a grid of coefficients in
one command. The optimizer fits one schedule, then validates that same plan
under each coefficient. Results appear in `validation.sensitivity`; the main
validation summary uses the first coefficient in the list. Duplicate values
are rejected.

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
To test within-day demand dependence, add `--daily-intensity-cv 0.35`. The
coefficient must be finite and non-negative. A value of zero uses the default
independent hourly Poisson model.

The report includes contact-weighted service, pooled daily capacity-compliance
rates, and a per-day breakdown for every plan. For the scenario plan, each
day-level validation result also shows its planning-sample compliance rate and
the validation-minus-training difference in percentage points. This exposes
day-specific generalization gaps that a pooled rate can hide. Wilson intervals
describe validation sampling uncertainty. They do not certify future service.
Paired bootstrap intervals for mean service differences condition on the
fitted plans. They do not account for planning-sample variation.

## Interpretation and limits

A shortage hour is a conservative whole-agent check. It means the schedule has
fewer agents than `ceil(realized_volume * agents_per_contact)`. It is separate
from contact-weighted service level. A day can pass the configured shortage
rule while still having a small amount of unserved contact volume in an allowed
shortage hour.

The demand is synthetic and uses a fixed contacts-per-agent ratio. The
independent default does not include forecast error or correlation. The
optional Gamma-Poisson sensitivity model includes one shared daily demand
factor, but it does not include queue carryover, service-time distributions,
skill groups, breaks, availability, or schedule recourse. A real staffing
decision needs calibrated demand data and operational constraints. The results
in this project are for method comparison and learning.
