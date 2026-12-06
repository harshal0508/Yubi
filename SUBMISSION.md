**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Harshal  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10895  
**GitHub Repository Link:** [https://github.com/harshal0508/Yubi]   
**Target Commit Hash:** Tag `submission` (`git rev-parse submission`)  

## 1. Problem Definition
Institutional fixed-income platforms require deterministic valuation across heterogeneous term sheets—day-count conventions, business-day rolls, stubs, amortization, embedded options, yield curves, and investor demand sensitivity—while sustaining high batch throughput without floating-point rounding drift.

## 2. Solution Approach with Use Case
**User workflow:**
1. Ingest JSON/CSV term sheets via `BondTermSheet` (Pydantic v2), rejecting malformed dates or negative coupons immediately.
2. Resolve T+1/T+2 settlement against `IndianHolidayCalendar` and generate coupon schedules (`short_front`, `long_front`, `short_back`, `long_back` stubs; month-end and Feb 29 preservation).
3. Price on yield or G-sec `YieldCurve` + credit spread, solve YTM/YTW, and compute analytical + bump-and-reprice risk metrics.
4. Estimate log-log OLS demand elasticity (`ln Q = a + b ln P`) from order-book data and attach `ElasticityEstimate` to `PriceResult`.
5. Run batch portfolio re-pricing via vectorized NumPy with proven `Decimal` parity.

**Key trade-off:** Separating a `Decimal` golden reference core from a vectorized `float64` NumPy fast path preserves 28-digit auditability for single-bond accounting while unlocking SIMD batch throughput.

## 3. User Interface Design
- **Primary CLI (`make run`)**: Non-blocking tabular valuation summary (dirty/accrued/clean prices, YTM/YTW, modified duration, convexity, DV01, risk cross-check, elasticity with 95% CI, and batch benchmark metrics) finishing in ~2 seconds.
- **Optional Web Workbench (`make ui`)**: Dependency-free `http.server` single-page dashboard for interactive term-sheet pricing and cash-flow inspection during live defense.

## 4. System Architecture & Technical Approach
- **Financial Math (`Decimal` core)**:
  - Five day-count functions (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT (ISDA)`).
  - Street-convention discounting $P_{\text{dirty}} = \sum_i CF_i (1 + y/m)^{-t_i}$ with ex-coupon negative accrued interest and equal-amortizing remainder absorption.
  - Analytical $D_{\text{mac}}, D_{\text{mod}}, \text{Convexity}, \text{DV01}$ cross-checked against central-difference bump-and-reprice ($\pm 1\text{ bp}$).
  - `YieldCurve` supporting `linear` zero-rate and `log_linear` discount-factor interpolation.
- **Root Finding & Demand**:
  - Newton-Raphson with analytical $dP/dy$ and automatic bracketed bisection fallback (`tol = 1e-10`), extended to callable/putable `yield_to_worst`.
  - OLS regression on `ln Q = a + b ln P` with custom Simpson-integrated Student-t CIs, `ΔQ%` per bp yield (`b * (-D_mod * 1e-4)`), and corridor-bounded revenue-maximizing price.
- **Data Structures & Fast Path**:
  - Precomputed padded `(N, K)` NumPy `float64` arrays (`cashflow_matrix`, `time_matrix`, boolean `mask`) evaluated via masked `np.exp(-t * np.log1p(y/m))`.

## 5. Invariants, Concurrency & Edge Conditions
40 deterministic `pytest` + Hypothesis tests verify:
- **Round-trip**: `|yield(price(y)) - y| < 1e-7` across random bonds and negative yields.
- **Monotonicity**: $P(y_1) > P(y_1 + \Delta y)$ strictly.
- **Par consistency**: `coupon == yield` implies `clean_price == 100` (`< 1e-9`) on every coupon date (`30/360 US`, `30E/360`).
- **Principal conservation**: $\sum \text{principal} = \text{face}$ exactly (`remaining_notional == 0`).
- **Numerical parity**: Fast NumPy path matches `Decimal` within `< 1e-10`.
- **Edge cases**: Feb 29 leap rolls, 31st-to-30th EOM rolls, Indian holidays, zero/negative yields, 1-day-to-maturity, inside-stub & coupon-date settlements, malformed inputs, and empty batches.
- **Concurrency**: All core valuation functions operate on immutable `frozen=True` dataclasses with zero shared mutable state, making them thread-safe.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Windows 11 (AMD64), Intel64 Family 6 Model 183 Stepping 1 (16 logical cores), 7.7 GiB RAM, Python 3.12.3, NumPy 2.2.6. Portfolio: `N = 2,000` randomized out-of-sample bonds (`benchmarks.md`).
- **Single-bond `Decimal` latency**: `p50 = 452.0 us`, `p95 = 1604.2 us`, `p99 = 2011.7 us`.
- **Naive `Decimal` loop**: `1412.46 ms` (`1,416 bonds/sec`).
- **Vectorized NumPy (precomputed schedules)**: `1.429 ms` (`1,399,693 bonds/sec`) → **`988.5x` speedup**.
- **Max clean-price parity error vs. `Decimal`**: `5.68e-14`.
- **Independent validation**: 3 hand-calculated bonds match to 7–9+ decimal places.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs**: Rectangular `(N, K)` padding trades $O(N \cdot K_{\max})$ memory for contiguous SIMD vectorization; precomputing schedules moves calendar logic out of the hot pricing loop.
- **10x Scale Bottlenecks & Remediation**: At 10x–100x scale (`20k–200k+` bonds), Python `prepare_batch` schedule generation and mixed short/long maturities inflating $K_{\max}$ become bottlenecks. Remediation: bucket bonds by `(frequency, remaining_periods)` into CSR/ragged arrays, vectorize schedule offsets, and parallelize batch chunks via `multiprocessing` or Cython/Numba.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools utilized**: Google Antigravity AI coding assistant.
- **Diagnosed flaw & fix**: In Phase 3 (`elasticity.py`), `_student_t_critical` initialized bisection on `[0.0, 1000.0]` and evaluated `_student_t_cdf_positive` using fixed `steps = 200`. At `t = 500.0`, step width `h = 2.5` skipped the Student-t peak near `0`, under-integrating the CDF below `0.975` and driving `t_crit` to `~700` (95% CI `[-102.3, +99.4]`). Fixed via exponential bracketing from `hi = 2.0`, scaling integration steps proportionally to `t_val`, and adding CI-width assertions (`AI_LOG.md`).
