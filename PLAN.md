# Stochastic Staffing OR: scope and assumptions

## Decision question

How does a staffing schedule chosen from expected hourly demand perform when
actual contact volume varies? This project compares the optimizer's plan with
repeated Poisson demand simulations. It is a small, reproducible teaching and
analysis example. It is not a production workforce-management system.

## Current workflow

1. Generate 14 days of synthetic hourly expected demand.
2. Choose among four modes. The hourly baseline chooses an integer agent
   count for each hour and trades labor cost against expected shortfall. The
   expected-demand shift mode covers each hour's whole-agent requirement with
   fixed-length shifts. Quantile-shift estimates one marginal demand quantile
   per hour. Scenario-shift uses full simulated paths and limits the number of
   planning paths that exceed a daily shortage-hour allowance.
3. Simulate realized demand with Poisson draws. Both planning modes keep
   planning draws separate from validation draws. They compare plans on shared
   validation replications and report contact-weighted service, daily or
   hourly capacity compliance, paired differences, and bootstrap intervals
   for mean service.

The CLI defaults to 200 Monte Carlo replications. `make demo` runs 500.
Both use deterministic seeds. The optimizer uses HiGHS when available and
falls back to CBC.

The shift mode requires the optional `ortools` extra. It solves each day
independently. It does not carry shifts across midnight or assign named
employees. CP-SAT uses one worker and a fixed seed. The report records whether
the solver proved optimality or returned a feasible result at its time limit.
The shift-start cap applies across all shift lengths at each hour.

Quantile-shift uses independent Poisson counts by hour and the empirical
`higher` quantile. Its target is marginal per hour. It does not promise the
same probability of coverage over an entire day. The interval on mean service
uses a percentile bootstrap over validation replications, conditional on one
fitted plan. It captures validation Monte Carlo variation for this assumed
data-generating process. It does not include planning-sample variation,
forecast, parameter, or model uncertainty.

Scenario-shift applies a sample-average chance constraint separately to each
day. A passing scenario day has no more than the configured number of
under-capacity hours. The optimizer permits at most
`floor((1 - service_confidence) * planning_scenarios)` failing paths per day.
It solves each day independently because the constraints and objective are
separable by day. The time limit applies to each daily CP-SAT solve. The
confidence target describes the finite training sample. Independent validation
rates are reported with Wilson intervals. Neither result is an operational
probability guarantee.

Scenario-shift defaults to independent hourly Poisson counts. Its optional
`daily_intensity_cv` parameter draws one mean-one Gamma multiplier per day and
shares it across that day's hourly Poisson rates. This preserves each hourly
mean and adds positive within-day covariance. Multipliers remain independent
across days. The coefficient is a sensitivity assumption, not an estimate from
observed demand. The full model and reproduction command are in
`docs/scenario-chance-constrained-staffing.md`.

## Model limits

- The hourly baseline optimizes each hour independently. The shift model
  enforces fixed-length coverage but does not assign named people or enforce
  availability, rest periods, breaks, or weekly hours.
- Capacity is a fixed linear contacts-per-agent ratio. It does not model
  service time, queue carryover, breaks, shrinkage, or skill groups.
- The demand curve is synthetic. It is not fitted to operational data.
- The service-level simulation measures the share of realized contacts that
  planned capacity can serve. It is not a queueing or wait-time simulation.
- Hourly demand coverage measures the fraction of hourly slots where planned
  linear capacity meets or exceeds realized volume. It weights each hour
  equally, while contact-weighted service weights each contact equally.
- The quantile target comes from synthetic independent Poisson demand. It does
  not model dependence across hours or days, forecast error, uncertain rates,
  queue carryover, or staffing recourse.
- Scenario-shift can use an optional shared daily intensity, but it does not
  model dependence across days, queue carryover, or changing hourly rate
  profiles. Its pass rule is a whole-agent capacity check. It does not bound
  shortage severity within an allowed shortage hour.

Use the output to study the difference between a plan based on expected demand
and outcomes under demand variation. Do not use it as a real staffing
recommendation without a validated demand model and operational constraints.
