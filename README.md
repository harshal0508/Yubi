# High-Precision Bond Pricing Engine (Yubi Challenge — Problem 1)

Deterministic, high-throughput bond pricing engine with a `decimal.Decimal` golden reference core and a vectorized NumPy fast path.

## Quick Start

```bash
make run
make test
make bench
```

Or via Docker:

```bash
docker build -t yubi-bondengine .
docker run --rm yubi-bondengine
```

## Scope & Explicit Assumptions

- **Price & Face Value Convention**: Prices are quoted per `100` face value; compounding frequency matches coupon frequency (annual compounding for zero-coupon bonds).
- **Day-Count Conventions**: Supports `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, and `ACT/ACT (ISDA)` (year-fraction split across leap/non-leap calendar years).
- **Calendar**: Uses weekends plus a configurable Indian market holiday set for business-day adjustments (`Following`, `Modified Following`, `Preceding`).
- **Price Elasticity of Demand**: Modeled via log-log OLS (`ln Q = a + b ln P`) on synthetic order-book/subscription data, with revenue optimization bounded to a realistic yield/price corridor when `|b| < 1`.
