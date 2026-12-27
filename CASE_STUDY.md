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
