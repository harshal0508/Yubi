# AI Assistance Audit Log

Running log of AI-generated flaws, incorrect assumptions, or subtle bugs encountered during development, along with diagnosis and fixes.

## Tools & Models Used
- Google Antigravity AI coding assistant

## Logged Incidents

### 1. Phase 3 — Student-t Critical Value Integration Aliasing (`elasticity.py`)
- **What went wrong**: `_student_t_critical` initialized bisection at `[0.0, 1000.0]` and called `_student_t_cdf_positive(t_val, df)` with a fixed `steps=200`. At the first midpoint `t_val=500.0`, the step size `h = 2.5` was far wider than the Student-t peak around `0`, causing Simpson's rule to under-integrate the peak and return `CDF < 0.975`. Bisection walked upward to `t_crit ~ 700` instead of `2.069` (`df=23`), inflating the 95% confidence interval to `[-102.3, +99.4]`.
- **Diagnosis**: Caught during `pytest` failure inspection of `ElasticityEstimate.ci_low` / `ci_high`.
- **Fix**: Replaced the fixed upper bracket `[0, 1000]` with exponential bracketing from `hi = 2.0` and scaled Simpson integration steps with `t_val` (`max(400, ceil(t_val * 40) * 2)`), plus added an explicit CI-width assertion (`ci_high - ci_low < 0.5`) in `tests/test_elasticity.py`.
