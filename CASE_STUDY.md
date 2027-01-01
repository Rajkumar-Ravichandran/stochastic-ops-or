# Case study: compare hourly and shift-based staffing under uncertainty

## Question

How does fixed-length shift coverage change labor hours and service outcomes
when both staffing plans are evaluated against the same noisy demand draws?

## Method

The example generates 14 days of synthetic expected hourly contact volume.
The hourly mixed-integer linear program chooses an integer agent count
independently for each hour. It trades agent-hour cost against expected
shortfall. The OR-Tools CP-SAT plan chooses 4-, 6-, or 8-hour shifts and
requires enough workers to cover every hour's expected volume. Both use the
same fixed contacts-per-agent ratio.

The evaluation draws Poisson contact volume for each hour. Both plans use the
same 200 seeded demand replications. The report includes mean and fifth
percentile contact-weighted service level and paired shift-minus-hourly
differences. With seed 0, the hourly plan uses 1,155 agent-hours and has mean
service level 0.9023. The shift plan uses 1,494 agent-hours and has mean
service level 0.9837. The mean paired service-level difference is 0.0814.
The 5th and 95th percentiles of paired differences are 0.0751 and 0.0875.
These are draw percentiles, not a confidence interval.
The complete reproducible summary is in
[reports/shift-comparison-seed0-200.json](reports/shift-comparison-seed0-200.json).

## Quantile-shift extension

The quantile-shift mode draws 1,000 planning scenarios from the same hourly
Poisson model and uses the empirical 95th percentile for each hour. It then
plans 4-, 6-, and 8-hour shifts. It evaluates the plan, expected-demand shifts,
and the hourly baseline on 200 shared validation draws with seeds separate
from planning.

For seed 0, the quantile-shift plan uses 1,772 agent-hours. Its mean simulated
contact-weighted service is 0.9993, compared with 0.9830 for expected-demand
shifts. Its mean hourly demand-coverage rate is 0.9909. The quantile plan uses
304 more agent-hours, or about 21% more, than expected-demand shifts. The mean
paired service difference is 0.0163. The conditional bootstrap 95% interval
for this mean difference is 0.0159 to 0.0166 under the simulated validation
process and the one fitted quantile plan. It does not include uncertainty from
the finite planning sample.

The 95th percentile applies to each hour separately. It is not a 95% daily
coverage guarantee. High simulated service follows from synthetic Poisson
demand and a fixed linear capacity ratio. These results do not predict
performance with operational data. See
[the saved report](reports/quantile-shift-seed0-200.json) for all inputs and
baseline results.

## Scenario-constrained shift extension

The scenario-shift plan uses full simulated demand paths. For each day, it
minimizes shift hours while requiring at least the requested share of planning
paths to have no more than one under-capacity hour. Both confidence settings
below use 1,000 planning paths and 1,000 independent validation paths, with
the same seed, demand curve, and 4-, 6-, and 8-hour shift choices. The
expected-shift baseline uses the same validation paths.

| Plan | Agent-hours | Mean contact service | Daily capacity compliance (95% Wilson interval) |
| --- | ---: | ---: | ---: |
| Expected-demand shifts | 1,468 | 0.9829 | 7.95% (7.51%–8.41%) |
| Scenario constraint, 98% planning target | 1,762 | 0.9993 | 97.71% (97.45%–97.95%) |
| Scenario constraint, 99% planning target | 1,790 | 0.9994 | 98.74% (98.54%–98.91%) |

The 99% target used 322 more agent-hours than expected-demand shifts, or
21.9% more. Its observed validation compliance was 98.74%, below the planning
target. The interval also remained below 99%. This is evidence that a finite
sample constraint does not guarantee out-of-sample compliance. Increasing the
planning target from 98% to 99% raised observed validation compliance by 1.03
percentage points and used 28 more agent-hours in this seeded example.

The mean service interval is conditional on each fitted plan. The Wilson
interval describes validation sampling error for these simulated draws. It
does not include variation across training samples or model uncertainty. Both
reports include all seeds, inputs, optimizer status, and baseline comparisons
for [98%](reports/scenario-shift-seed0-1000-conf98.json) and
[99%](reports/scenario-shift-seed0-1000-conf99.json).

## Shared daily demand intensity sensitivity

The optional Gamma-Poisson model shares one mean-one demand multiplier across
all hours in each day. The coefficient of variation is 0.35 for this
sensitivity run. It is an assumption, not a calibration from observed demand.
The run uses the same expected-volume seed, planning seed, validation seeds,
1,000 planning paths, and 1,000 validation paths as the independent-Poisson
99% case above.

| Demand model and run | Scenario-plan hours | Mean contact service | Daily capacity compliance (95% Wilson interval) |
| --- | ---: | ---: | ---: |
| Independent hourly Poisson | 1,790 | 0.9994 | 98.74% (98.54%–98.91%) |
| Shared daily intensity, CV 0.35, run 1 | 2,834 | 0.9903 | 98.46% (98.25%–98.66%) |
| Shared daily intensity, CV 0.35, run 2 | 2,836 | 0.9899 | 98.42% (98.20%–98.62%) |

Both correlated-demand runs use 1,044–1,046 more paid agent-hours than the
independent plan. Their observed validation compliance is below the 99%
training target. CP-SAT returned feasible schedules and did not prove that
their cost is minimal. The same random seeds produced two-hour incumbent
variation because the solver stopped at its wall-clock limit. The service and
compliance results show how plans fitted to the independent model performed
under within-day intensity variation in these simulations. They do not
establish a real-world demand effect. See the full [first run](reports/scenario-shift-gamma-cv035-seed0-1000-run1.json)
and [repeat run](reports/scenario-shift-gamma-cv035-seed0-1000-run2.json) for
seeds, solver status, and validation details.

## Paired validation correlation sensitivity grid

This run fits one plan with daily intensity CV 0.35, then evaluates that fixed
plan at three validation CV values. It uses 500 planning paths and 500
validation paths per day over 14 synthetic days. The scenario plan uses 2,412
agent-hours; the expected-demand shift plan uses 1,468. CP-SAT returned a
feasible scenario plan and did not prove optimality. The grid shares the same
Gamma-intensity and conditional-Poisson uniforms across CV values. This keeps
the demand models' marginal distributions and pairs each validation path.

| Validation CV | Matches planning | Scenario-plan daily capacity compliance (95% Wilson interval) | Mean contact service | Paired service difference from CV 0.00 (95% bootstrap interval) |
| ---: | :---: | ---: | ---: | ---: |
| 0.00 | No | 100.00% (99.95%–100.00%) | 0.9903 | 0.00 pp (0.00–0.00) |
| 0.35 | Yes | 94.11% (93.54%–94.64%) | 0.9854 | −0.49 pp (−0.57 to −0.42) |
| 0.70 | No | 83.64% (82.76%–84.49%) | 0.9320 | −5.83 pp (−6.32 to −5.35) |

In this seeded simulation, higher validation correlation reduced daily
capacity compliance and contact service for the same schedule. The paired
bootstrap intervals condition on the one fitted plan and the synthetic demand
model. They do not include planning-sample uncertainty. The CV values are
assumptions without observed-data calibration. The scenario plan also costs
64.3% more agent-hours than the expected-demand shift baseline. This run does
not establish that the extra cost is useful in a real operation. The full
[paired validation grid report](reports/scenario-shift-cv035-validation-grid-paired-seed0-500.json)
records inputs, validation seed IDs, per-day outcomes, paired differences,
and solver status.

Reproduce the run with:

```bash
.venv/bin/python -m staffing.cli --mode scenario-shift --days 14 --seed 0 \
  --planning-mc 500 --service-confidence 0.95 \
  --max-shortage-hours-per-day 1 --daily-intensity-cv 0.35 \
  --validation-daily-intensity-cv 0.0 \
  --validation-daily-intensity-cv 0.35 \
  --validation-daily-intensity-cv 0.70 --mc 500 --shift-lengths 4,6,8
```

## Interpretation

The service-level percentiles summarize outcomes within the simulated draws.
They are not statistical confidence bounds. The observed 8.14 percentage-point
mean difference also comes with 339 more paid agent-hours for the shift plan.
The values depend on the synthetic demand curve, Poisson assumption, capacity
ratio, shift lengths, and hourly cost settings. The comparison does not show
that either plan is superior for a real operation.

## Limitations

The shift plan does not assign named employees or enforce availability, breaks,
rest rules, pay premiums, queue carryover, service-time distributions, or skill
coverage. It solves each day independently. The model is useful for comparing
optimization assumptions under demand variation. It does not support
operational staffing decisions without real demand data and validated
workforce and queueing constraints.
