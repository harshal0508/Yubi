# Empirical Benchmarks

## Environment
- **OS**: Windows 11 (AMD64)
- **CPU**: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (16 logical cores)
- **RAM**: 7.7 GiB
- **Python**: 3.12.3
- **NumPy**: 2.2.6

## Results (N = 2,000 randomized out-of-sample bonds)

| Metric | Value |
|---|---|
| Single-bond Decimal p50 latency | 452.0 us |
| Single-bond Decimal p95 latency | 1604.2 us |
| Single-bond Decimal p99 latency | 2011.7 us |
| Naive Decimal batch time | 1412.46 ms (1,416 bonds/sec) |
| Vectorized NumPy batch time (precomputed schedules) | 1.429 ms (1,399,693 bonds/sec) |
| Batch speedup vs. naive loop | **988.5x** |
| Max clean-price parity error vs. Decimal | 5.68e-14 |
