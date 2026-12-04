"""Performance benchmarking suite comparing Decimal golden engine vs. vectorized NumPy fast path."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np

from bondengine.calendar import BusinessDayConvention
from bondengine.cashflows import AmortizationType, CashFlow, generate_cashflows
from bondengine.daycount import DayCountConvention
from bondengine.fast import BatchBondInput, prepare_batch, price_batch_fast
from bondengine.pricing import price_from_yield
from bondengine.schedule import Frequency, StubType, generate_schedule


@dataclass(frozen=True)
class BenchmarkReport:
    """Measured latency, throughput, speedup, and numerical parity metrics."""

    n_bonds: int
    single_p50_us: float
    single_p95_us: float
    single_p99_us: float
    naive_total_ms: float
    naive_throughput_bps: float
    fast_total_ms: float
    fast_throughput_bps: float
    speedup: float
    max_abs_diff: float
    python_version: str
    numpy_version: str
    cpu_info: str
    ram_gb: str


def _get_ram_gb() -> str:
    """Read system RAM in GiB without external dependencies."""
    if sys.platform.startswith("win"):
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return f"{stat.ullTotalPhys / (1024 ** 3):.1f} GiB"
    elif os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return f"{kb / (1024 ** 2):.1f} GiB"
    return "Unknown"


def _build_random_portfolio(
    n_bonds: int, seed: int = 20261204
) -> tuple[list[BatchBondInput], list[Decimal], list[float]]:
    rng = random.Random(seed)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    dcs = [
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
    ]
    amorts = [AmortizationType.BULLET, AmortizationType.AMORTIZING_EQUAL]

    items: list[BatchBondInput] = []
    yields_dec: list[Decimal] = []
    yields_flt: list[float] = []

    for _ in range(n_bonds):
        issue = date(2024, rng.randint(1, 12), rng.randint(1, 28))
        years = rng.randint(1, 10)
        maturity = date(issue.year + years, issue.month, issue.day)
        freq = rng.choice(freqs)
        dc = rng.choice(dcs)
        amort = rng.choice(amorts)
        coupon = Decimal(str(round(rng.uniform(0.04, 0.11), 4)))
        yld = Decimal(str(round(rng.uniform(0.03, 0.13), 4)))
        settle = issue + timedelta(days=rng.randint(0, 200))

        sched = generate_schedule(issue, maturity, freq, StubType.SHORT_FRONT, BusinessDayConvention.UNADJUSTED)
        flows: list[CashFlow] = generate_cashflows(sched, coupon, dc, Decimal("100"), amort)
        items.append(
            BatchBondInput(
                settlement_date=settle,
                cashflows=flows,
                frequency=freq,
                day_count=dc,
                coupon_rate=coupon,
            )
        )
        yields_dec.append(yld)
        yields_flt.append(float(yld))

    return items, yields_dec, yields_flt


def run_benchmark(n_bonds: int = 2000, write_markdown: bool = True) -> BenchmarkReport:
    """Run latency, throughput, and parity benchmarks and optionally write benchmarks.md."""
    items, yields_dec, yields_flt = _build_random_portfolio(n_bonds=n_bonds)
    prepared = prepare_batch(items)
    yields_np = np.asarray(yields_flt, dtype=np.float64)

    # Single-bond latency distribution (Decimal reference engine)
    sample_count = min(500, n_bonds)
    latencies_us: list[float] = []
    for i in range(sample_count):
        b = items[i]
        y = yields_dec[i]
        t0 = time.perf_counter_ns()
        price_from_yield(b.settlement_date, b.cashflows, y, b.frequency, b.day_count, b.coupon_rate)
        t1 = time.perf_counter_ns()
        latencies_us.append((t1 - t0) / 1000.0)

    lat_arr = np.asarray(latencies_us, dtype=np.float64)
    p50_us, p95_us, p99_us = np.percentile(lat_arr, [50, 95, 99])

    # Naive Decimal loop throughput across full portfolio
    t0 = time.perf_counter()
    dec_clean = [
        float(
            price_from_yield(b.settlement_date, b.cashflows, y, b.frequency, b.day_count, b.coupon_rate).clean_price
        )
        for b, y in zip(items, yields_dec)
    ]
    naive_sec = time.perf_counter() - t0

    # Warmup + Vectorized NumPy batch pricer (steady-state pricing kernel)
    _ = price_batch_fast(prepared, yields_np)
    repeats = 20
    t0 = time.perf_counter()
    fast_res = None
    for _ in range(repeats):
        fast_res = price_batch_fast(prepared, yields_np)
    fast_sec = (time.perf_counter() - t0) / repeats

    assert fast_res is not None
    max_abs_diff = float(np.max(np.abs(np.asarray(dec_clean, dtype=np.float64) - fast_res.clean_prices)))

    naive_bps = n_bonds / naive_sec
    fast_bps = n_bonds / fast_sec
    speedup = naive_sec / fast_sec

    cpu_label = platform.processor() or platform.machine()
    cores = os.cpu_count() or 1
    report = BenchmarkReport(
        n_bonds=n_bonds,
        single_p50_us=float(p50_us),
        single_p95_us=float(p95_us),
        single_p99_us=float(p99_us),
        naive_total_ms=naive_sec * 1000.0,
        naive_throughput_bps=naive_bps,
        fast_total_ms=fast_sec * 1000.0,
        fast_throughput_bps=fast_bps,
        speedup=speedup,
        max_abs_diff=max_abs_diff,
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        cpu_info=f"{cpu_label} ({cores} logical cores)",
        ram_gb=_get_ram_gb(),
    )

    if write_markdown:
        md = (
            "# Empirical Benchmarks\n\n"
            "## Environment\n"
            f"- **OS**: {platform.system()} {platform.release()} ({platform.machine()})\n"
            f"- **CPU**: {report.cpu_info}\n"
            f"- **RAM**: {report.ram_gb}\n"
            f"- **Python**: {report.python_version}\n"
            f"- **NumPy**: {report.numpy_version}\n\n"
            f"## Results (N = {report.n_bonds:,} randomized out-of-sample bonds)\n\n"
            "| Metric | Value |\n"
            "|---|---|\n"
            f"| Single-bond Decimal p50 latency | {report.single_p50_us:.1f} us |\n"
            f"| Single-bond Decimal p95 latency | {report.single_p95_us:.1f} us |\n"
            f"| Single-bond Decimal p99 latency | {report.single_p99_us:.1f} us |\n"
            f"| Naive Decimal batch time | {report.naive_total_ms:.2f} ms ({report.naive_throughput_bps:,.0f} bonds/sec) |\n"
            f"| Vectorized NumPy batch time (precomputed schedules) | {report.fast_total_ms:.3f} ms ({report.fast_throughput_bps:,.0f} bonds/sec) |\n"
            f"| Batch speedup vs. naive loop | **{report.speedup:.1f}x** |\n"
            f"| Max clean-price parity error vs. Decimal | {report.max_abs_diff:.2e} |\n"
        )
        Path("benchmarks.md").write_text(md, encoding="utf-8")

    return report


def main() -> None:
    """CLI entry point for `make bench`."""
    rep = run_benchmark(n_bonds=2000, write_markdown=True)
    print(f"Benchmarked N={rep.n_bonds} bonds | Python {rep.python_version} | NumPy {rep.numpy_version}")
    print(f"Single-bond Decimal latency (us): p50={rep.single_p50_us:.1f}, p95={rep.single_p95_us:.1f}, p99={rep.single_p99_us:.1f}")
    print(f"Naive Decimal loop: {rep.naive_total_ms:.2f} ms ({rep.naive_throughput_bps:,.0f} bonds/s)")
    print(f"Vectorized NumPy:   {rep.fast_total_ms:.3f} ms ({rep.fast_throughput_bps:,.0f} bonds/s) -> {rep.speedup:.1f}x speedup")
    print(f"Max clean-price parity diff vs Decimal: {rep.max_abs_diff:.2e}")
    print("Wrote benchmarks.md")


if __name__ == "__main__":
    main()
