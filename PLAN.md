# Stochastic Staffing OR: scope and assumptions

## Decision question

How does a staffing schedule chosen from expected hourly demand perform when
actual contact volume varies? This project compares the optimizer's plan with
repeated Poisson demand simulations. It is a small, reproducible teaching and
analysis example. It is not a production workforce-management system.

## Current workflow

1. Generate 14 days of synthetic hourly expected demand.
2. Compare two staffing plans. The default chooses an integer agent count for
   each hour and trades labor cost against expected shortfall. The optional
   OR-Tools CP-SAT mode covers each hour's whole-agent requirement with
   fixed-length shifts and minimizes paid agent-hours.
3. Simulate realized demand with Poisson draws and report mean and fifth
   percentile contact-weighted service level.

The CLI defaults to 200 Monte Carlo replications. `make demo` runs 500.
Both use deterministic seeds. The optimizer uses HiGHS when available and
falls back to CBC.

The shift mode requires the optional `ortools` extra. It solves each day
independently. It does not carry shifts across midnight or assign named
employees. CP-SAT uses one worker and a fixed seed. The report records whether
the solver proved optimality or returned a feasible result at its time limit.
The shift-start cap applies across all shift lengths at each hour.

## Model limits

- The hourly baseline optimizes each hour independently. The shift model
  enforces fixed-length coverage but does not assign named people or enforce
  availability, rest periods, breaks, or weekly hours.
- Capacity is a fixed linear contacts-per-agent ratio. It does not model
  service time, queue carryover, breaks, shrinkage, or skill groups.
- The demand curve is synthetic. It is not fitted to operational data.
- The service-level simulation measures the share of realized contacts that
  planned capacity can serve. It is not a queueing or wait-time simulation.

Use the output to study the difference between a plan based on expected demand
and outcomes under demand variation. Do not use it as a real staffing
recommendation without a validated demand model and operational constraints.
