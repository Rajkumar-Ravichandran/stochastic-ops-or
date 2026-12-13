# Case study: plan on expected demand, evaluate under uncertainty

## Question

What happens when an hourly staffing plan is optimized against expected demand,
then evaluated against noisy demand?

## Method

The example generates 14 days of synthetic expected hourly contact volume. A
mixed-integer linear program chooses an integer agent count independently for
each hour. It minimizes agent-hour cost plus a penalty for expected contacts
above planned capacity. Capacity is a fixed contacts-per-agent ratio.

The evaluation draws Poisson contact volume for each hour and repeats the
simulation. The CLI reports mean and fifth percentile contact-weighted service
level, plus total scheduled agent-hours. The CLI default is 200 replications;
`make demo` uses 500. Seeds make both runs reproducible. The solver uses HiGHS
when installed and CBC as a fallback.

## Interpretation

The fifth percentile summarizes low-service outcomes within these simulated
draws. It is not a statistical confidence bound. The values depend on the
synthetic demand curve, Poisson assumption, capacity ratio, and cost settings.

## Limitations

The model optimizes each hour independently. It does not enforce shifts, breaks,
staff continuity, queue carryover, service-time distributions, or skill
coverage. It is useful for demonstrating optimization under demand variation.
It does not support operational staffing decisions without real demand data and
validated workforce and queueing constraints.
