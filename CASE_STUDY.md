# Case study — plan on mean, judge on distribution

**Optimizer:** CBC solver minimizes agent cost + backlog penalty on **expected** volume.

**Reality check:** 200–500 MC draws with Poisson noise; report mean and p05 service level.

**Skeptic:** “MILP does not match call center reality.”  
**Response:** Wave 3 teaches **policy + uncertainty**; constraints upgrade later.