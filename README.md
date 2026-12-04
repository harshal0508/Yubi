# High-Precision Bond Pricing Engine (Yubi Challenge — Problem 1)

Deterministic, high-throughput fixed-income pricing, risk, and demand-elasticity engine with a `decimal.Decimal` golden reference core and a vectorized NumPy fast path proven numerically equivalent.

## One-Command Execution

```bash
make run
```

Other targets:

```bash
make test    # Run full unit, parity, and Hypothesis invariant test suite
make bench   # Generate latency, throughput, speedup, and parity report (benchmarks.md)
make ui      # Optional interactive single-page web UI on http://127.0.0.1:8050
```

Or via Docker (pinned `python:3.11.11-slim-bookworm`):

```bash
docker build --no-cache -t yubi-bondengine .
docker run --rm yubi-bondengine
```

## Architecture Flow

```mermaid
flowchart LR
    A["Term Sheet JSON/CSV (Pydantic)"] --> B["Calendar & Schedule (Indian Holidays, Stubs, Rolls)"]
    B --> C["Cash Flows (Bullet, Amortizing, Zero)"]
    C --> D["Golden Reference Engine (Decimal)"]
    C --> E["Vectorized Batch Fast Path (NumPy)"]
    D --> F["YTM / YTW Solver (Newton + Bisection)"]
    D --> G["Risk Engine (Analytical & Bump-Reprice)"]
    D --> H["Yield Curve (G-Sec + Spread, Linear/Log-Linear)"]
    G --> I["Price Elasticity OLS (ln Q = a + b ln P)"]
    D -. "Parity < 1e-10" .- E
```

```text
Term Sheet (JSON/CSV) ─► Schedule & Indian Calendar ─► Cash Flows (Decimal)
                                                               │
             ┌─────────────────────────────────────────────────┴────────────────────────────────────────┐
             ▼                                                                                          ▼
   Golden Decimal Core                                                                     NumPy Fast Batch Path
   ├─ Price / Accrued / Ex-Coupon / Curve                                                  └─ Padded (N,K) exp(-t*log1p(y/m))
   ├─ Newton-Raphson + Bisection YTM & YTW                                                    (proven parity < 1e-10 vs Decimal)
   ├─ Analytical & Bump-Reprice Risk (D_mac, D_mod, Convexity, DV01)
   └─ Log-Log OLS Price Elasticity + 95% Student-t CI
```

## Project Layout

```text
yubi-challenge-1/
├── README.md            # Architecture flow, run commands, assumptions
├── SUBMISSION.md        # <= 800-word technical submission report
├── Dockerfile           # Pinned python:3.11.11-slim-bookworm container
├── Makefile             # run, test, bench, ui
├── requirements.txt     # Strictly pinned (==) dependencies
├── AI_LOG.md            # Honest audit log of AI flaws and fixes
├── benchmarks.md        # Measured latency, throughput, and parity output
├── src/bondengine/
│   ├── __init__.py
│   ├── __main__.py      # `make run` end-to-end pipeline
│   ├── calendar.py      # Indian holiday calendar & roll conventions
│   ├── cashflows.py     # Bullet, amortizing, and zero-coupon flows
│   ├── curve.py         # Linear & log-linear zero curves + spread pricing
│   ├── daycount.py      # 30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT (ISDA)
│   ├── elasticity.py    # Log-log OLS demand elasticity + yield sensitivity
│   ├── fast.py          # Vectorized NumPy batch pricer
│   ├── models.py        # Pydantic v2 term-sheet schemas & CSV/JSON parsers
│   ├── pricing.py       # Dirty/clean price, accrued, ex-coupon, T+N lag
│   ├── risk.py          # Analytical & bump-and-reprice durations, convexity, DV01
│   ├── schedule.py      # Coupon schedules, stubs, month-end preservation
│   ├── solver.py        # Newton-Raphson + bisection YTM & YTW solver
│   ├── bench.py         # Latency/throughput benchmark harness
│   └── ui.py            # Optional dependency-free single-page web UI
└── tests/
    ├── README.md
    ├── test_daycount.py
    ├── test_schedule_cashflows.py
    ├── test_pricing_solver.py
    ├── test_term_sheet_risk.py
    ├── test_elasticity.py
    ├── test_fast_parity.py
    └── test_invariants.py
```

## Explicit Domain & Modeling Assumptions

- **Quotation & Compounding**: Prices are quoted per `100` face value; compounding frequency matches coupon frequency (annual compounding for zero-coupon bonds).
- **Day-Count**: `ACT/ACT (ISDA)` splits year fractions across leap (`366`) and non-leap (`365`) calendar years.
- **Calendar**: Uses weekends plus configurable Indian national/market holidays (`IndianHolidayCalendar`).
- **Yield-to-Worst**: Defined as `min(YTM, all future YTCs)` per fixed-income market convention; put yields (`YTP`) are solved and reported alongside.
- **Price Elasticity of Demand**: Modeled as `ln Q = a + b ln P` via OLS on synthetic order-book/subscription data with Student-t CIs; because constant-elasticity revenue `R(P) = P * Q(P)` is monotonic when `b != -1`, revenue maximization is bounded to a configurable issuer price corridor `[P_min, P_max]`.
