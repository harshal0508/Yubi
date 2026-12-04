# Test Suite & Invariant Catalog

All randomized tests use deterministic seeds (`derandomize=True` in Hypothesis and fixed PRNG seeds elsewhere) and never rely on hardcoded sample outputs.

## Core Invariants (`tests/test_invariants.py`)

| Invariant | What It Proves |
|---|---|
| **Round-trip (`yield(price(y)) == y`)** | Inverse consistency of street-convention pricing and Newton-Raphson + bisection YTM solver across random dates, frequencies, stubs, amortizations, day counts, and negative yields (`< 1e-7`). |
| **Monotonicity (`P(y1) > P(y1 + dy)`)** | Present-value convexity/monotonicity: dirty and clean prices strictly decrease with increasing yield across all positive-cashflow structures. |
| **Par Bond (`coupon == yield -> clean == 100`)** | Exact discount/coupon consistency on `30/360 US` and `30E/360` schedules on issue and every interior coupon date (`AI == 0`, `clean == 100` within `1e-9`). |
| **Principal Conservation (`sum(principal) == face`)** | Zero rounding drift across bullet and equal-amortizing schedules regardless of face value or period count (`remaining_notional == 0` at maturity). |
| **Fast/Reference Parity (`NumPy == Decimal`)** | Vectorized `float64` batch pricer matches the `Decimal` golden reference within `1e-10` across all conventions and frequencies. |

## Edge Cases & Domain Suites
- `tests/test_daycount.py`: All 5 conventions (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT (ISDA)`), Feb 28/29 rules, leap-year splits, invalid date order.
- `tests/test_schedule_cashflows.py`: Indian market holiday rolls, Modified Following month-end rollback, short/long front/back stubs, Feb 29 rolls.
- `tests/test_pricing_solver.py`: 3 independent hand-calculated bonds matching to 7–9+ decimals + forced bisection fallback.
- `tests/test_term_sheet_risk.py`: Pydantic JSON/CSV validation, analytical vs. bump-and-reprice risk parity on 12 random bonds, yield curves, call/put YTW, ex-coupon, T+1/T+2.
- `tests/test_elasticity.py`: Known elasticity recovery within 95% Student-t CI + degenerate inputs.
- `tests/test_fast_parity.py`: 100-bond randomized fast/Decimal parity + empty batch guard.
- `tests/test_invariants.py` (edge cases): Feb 29 & 31st-to-30th month-end rolls, Indian holidays, zero/negative yields, 1-day-to-maturity, coupon-date & inside-stub settlements, malformed input, empty batch.
