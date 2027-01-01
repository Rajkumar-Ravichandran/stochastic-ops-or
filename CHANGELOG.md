# Changelog

## 2027-01-01

- Add an Erlang A queue baseline with caller abandonment, stationary queue metrics, bounded tail calculation, and staffing search against abandonment and occupancy targets.
- Keep the log-space tail check linear in the number of states and add a closed-form M/M/1+M regression case.
- Add a deterministic 3-by-3 Erlang C sensitivity grid for call-volume and handle-time changes, with staffing deltas and explicit infeasible or unrepresentable scenarios.
- Add a standalone Erlang C staffing baseline with explicit M/M/c assumptions, a service-level target, and an occupancy cap.
- Pair validation scenarios across multiple daily-intensity CV values with common Gamma and Poisson inverse-CDF quantiles. Add paired service-level intervals, deterministic seed metadata, distribution checks, and a reproducible case study. Single-CV runs retain their prior validation sampler.
