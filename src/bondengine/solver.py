"""Yield-to-maturity solver: Newton-Raphson with guaranteed bisection fallback."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from bondengine.cashflows import CashFlow
from bondengine.daycount import DayCountConvention
from bondengine.pricing import _period_times, accrued_interest, price_from_yield
from bondengine.schedule import Frequency

DEFAULT_YIELD_TOL = Decimal("1e-10")


def _price_and_derivative(
    settlement_date: date,
    future_flows: list[CashFlow],
    times: list[Decimal],
    annual_yield: Decimal,
    m: Decimal,
) -> tuple[Decimal, Decimal]:
    """Return (dirty_price, d(dirty_price)/dy) at `annual_yield`."""
    base = Decimal("1") + annual_yield / m
    dirty = Decimal("0")
    d_dirty = Decimal("0")
    for cf, t in zip(future_flows, times):
        df = base ** (-t)
        dirty += cf.total_amount * df
        d_dirty += -(t / m) * cf.total_amount * (base ** (-t - Decimal("1")))
    return dirty, d_dirty


def yield_to_maturity(
    settlement_date: date,
    cashflows: list[CashFlow],
    target_clean_price: Decimal,
    frequency: Frequency | int,
    day_count: DayCountConvention | str,
    coupon_rate: Decimal = Decimal("0"),
    face_value: Decimal = Decimal("100"),
    initial_guess: Decimal | None = None,
    tol: Decimal = DEFAULT_YIELD_TOL,
    max_iter: int = 100,
) -> Decimal:
    """Solve for annualized yield-to-maturity given a target clean price.

    Algorithm:
        1. Try Newton-Raphson using exact analytical dP/dy from `initial_guess`
           (defaults to `coupon_rate` or 5% for zero-coupon) with domain clamping
           to keep `1 + y/m > 0`.
        2. If Newton diverges, stalls, or hits the domain boundary, fall back to
           bracketed bisection on `[lo, hi]` with tolerance `tol` (default 1e-10).
    """
    freq = Frequency(frequency)
    dc = DayCountConvention(day_count)
    m = Decimal(1 if freq == Frequency.ZERO else freq.value)

    future_flows = [cf for cf in cashflows if cf.payment_date > settlement_date]
    if not future_flows:
        raise ValueError("No future cash flows after settlement_date")
    if target_clean_price <= Decimal(0):
        raise ValueError("target_clean_price must be positive")

    ai = accrued_interest(settlement_date, cashflows, coupon_rate, dc, face_value)
    target_dirty = target_clean_price + ai
    times = _period_times(settlement_date, future_flows, freq, dc)

    y = initial_guess if initial_guess is not None else (coupon_rate if coupon_rate > 0 else Decimal("0.05"))
    min_y = -m + Decimal("1e-6")

    # Phase 1: Newton-Raphson
    for _ in range(max_iter):
        if y <= min_y:
            break
        p, dp = _price_and_derivative(settlement_date, future_flows, times, y, m)
        diff = p - target_dirty
        if abs(diff) <= tol:
            return y
        if dp == Decimal(0):
            break
        step = diff / dp
        y_next = y - step
        if y_next <= min_y or abs(y_next) > Decimal("50"):
            break
        if abs(y_next - y) <= tol:
            return y_next
        y = y_next

    # Phase 2: Bisection fallback (strictly decreasing price in yield)
    lo = max(min_y, Decimal("-0.95") * m)
    hi = Decimal("2.0")

    def f(yv: Decimal) -> Decimal:
        return price_from_yield(
            settlement_date, cashflows, yv, freq, dc, coupon_rate, face_value
        ).dirty_price - target_dirty

    f_lo = f(lo)
    while f_lo < Decimal(0) and lo > min_y:
        lo = (lo + min_y) / Decimal(2)
        if abs(lo - min_y) < Decimal("1e-9"):
            break
        f_lo = f(lo)

    f_hi = f(hi)
    while f_hi > Decimal(0) and hi < Decimal("100"):
        hi *= Decimal("2")
        f_hi = f(hi)

    if f_lo < Decimal(0) or f_hi > Decimal(0):
        raise ValueError("Failed to bracket yield-to-maturity root")

    for _ in range(max_iter * 2):
        mid = (lo + hi) / Decimal(2)
        f_mid = f(mid)
        if abs(f_mid) <= tol or (hi - lo) / Decimal(2) <= tol:
            return mid
        if f_mid > Decimal(0):
            lo = mid
        else:
            hi = mid

    return (lo + hi) / Decimal(2)
