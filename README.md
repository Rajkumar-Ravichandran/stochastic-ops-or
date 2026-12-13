# stochastic-ops-or

An offline staffing optimization example. It chooses hourly agent counts from
expected demand, then measures service level under simulated Poisson demand.
The model is designed for learning and analysis, not for production staffing.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check && make demo
```

The report compares agent cost and expected shortfall with the mean and fifth
percentile service level from repeated simulations. The fifth percentile is a
simulation summary, not a confidence bound.

The demand is synthetic. The model does not include shifts, breaks, queue
carryover, service times, shrinkage, or skill groups. Review [PLAN.md](PLAN.md)
and [CASE_STUDY.md](CASE_STUDY.md) for the method and its limits.
