# stochastic-ops-or

MILP staffing from **expected** hourly volume, then **Monte Carlo** service level on **realized** Poisson demand.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check && make demo
```

**Decision:** Trade agent hours vs backlog cost with a stated service-level distribution.

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).