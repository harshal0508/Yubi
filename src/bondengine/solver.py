"""Yield-to-maturity solver: Newton-Raphson with guaranteed bisection fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

from bondengine.cashflows import CashFlow
from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.models import CallPutOption
from bondengine.pricing import _period_times, accrued_interest, is_ex_coupon, price_from_yield
from bondengine.schedule import Frequency

DEFAULT_YIELD_TOL = Decimal("1e-10")


@dataclass(frozen=True)
class OptionYield:
    """Solved yield to a specific call or put exercise date."""

    option_date: date
    option_type: str
    strike_price: Decimal
    yield_value: Decimal


@dataclass(frozen=True)
class YieldToWorstResult:
    """Yield-to-maturity, per-option yields, and yield-to-worst summary."""

    yield_to_worst: Decimal
    worst_date: date
    worst_type: str
    yield_to_maturity: Decimal
    option_yields: tuple[OptionYield, ...]


def _price_and_derivative(
    future_flows: list[CashFlow],
    times: list[Decimal],
    annual_yield: Decimal,
    m: Decimal,
    ex_first_coupon: bool = False,
) -> tuple[Decimal, Decimal]:
    """Return (dirty_price, d(dirty_price)/dy) at `annual_yield`."""
    base = Decimal("1") + annual_yield / m
    dirty = Decimal("0")
    d_dirty = Decimal("0")
    for idx, (cf, t) in enumerate(zip(future_flows, times)):
        amount = cf.principal_amount if (idx == 0 and ex_first_coupon) else cf.total_amount
        df = base ** (-t)
        dirty += amount * df
        d_dirty += -(t / m) * amount * (base ** (-t - Decimal("1")))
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
    ex_coupon_days: int = 0,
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

    ai, ex_flag = accrued_interest(
        settlement_date,
        cashflows,
        coupon_rate,
        dc,
        face_value,
        ex_coupon_days=ex_coupon_days,
        return_ex_flag=True,
    )
    target_dirty = target_clean_price + ai
    times = _period_times(settlement_date, future_flows, freq, dc)

    y = initial_guess if initial_guess is not None else (coupon_rate if coupon_rate > 0 else Decimal("0.05"))
    min_y = -m + Decimal("1e-6")

    # Phase 1: Newton-Raphson
    for _ in range(max_iter):
        if y <= min_y:
            break
        p, dp = _price_and_derivative(future_flows, times, y, m, ex_first_coupon=ex_flag)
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
            settlement_date, cashflows, yv, freq, dc, coupon_rate, face_value, ex_coupon_days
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


def _truncate_flows_for_option(
    cashflows: list[CashFlow],
    option: CallPutOption,
    coupon_rate: Decimal,
    day_count: DayCountConvention,
) -> list[CashFlow]:
    """Truncate cash flows at `option.option_date`, redeeming at `option.strike_price`."""
    truncated: list[CashFlow] = []
    for cf in cashflows:
        if cf.payment_date < option.option_date:
            truncated.append(cf)
            continue

        notional = cf.remaining_notional + cf.principal_amount
        if cf.payment_date == option.option_date:
            coupon = cf.coupon_amount
            alpha = cf.year_fraction
        else:
            alpha = year_fraction(cf.accrual_start, option.option_date, day_count)
            coupon = notional * coupon_rate * alpha

        truncated.append(
            CashFlow(
                payment_date=option.option_date,
                accrual_start=cf.accrual_start,
                accrual_end=option.option_date,
                coupon_amount=coupon,
                principal_amount=option.strike_price,
                total_amount=coupon + option.strike_price,
                remaining_notional=Decimal("0"),
                year_fraction=alpha,
            )
        )
        break
    return truncated


def yield_to_worst(
    settlement_date: date,
    cashflows: list[CashFlow],
    target_clean_price: Decimal,
    frequency: Frequency | int,
    day_count: DayCountConvention | str,
    options: Sequence[CallPutOption],
    coupon_rate: Decimal = Decimal("0"),
    face_value: Decimal = Decimal("100"),
    ex_coupon_days: int = 0,
    tol: Decimal = DEFAULT_YIELD_TOL,
) -> YieldToWorstResult:
    """Compute Yield-to-Worst across maturity and embedded call/put schedule.

    Convention:
        - Solves YTM to maturity and YTC/YTP for every option with `option_date > settlement_date`.
        - Standard YTW is `min(YTM, all YTCs)` (calls cap upside when rates fall);
          put yields (YTP) are reported alongside in `option_yields`.
    """
    dc = DayCountConvention(day_count)
    ytm = yield_to_maturity(
        settlement_date,
        cashflows,
        target_clean_price,
        frequency,
        dc,
        coupon_rate=coupon_rate,
        face_value=face_value,
        tol=tol,
        ex_coupon_days=ex_coupon_days,
    )

    worst_yield = ytm
    worst_date = cashflows[-1].payment_date
    worst_type = "maturity"
    solved_options: list[OptionYield] = []

    for opt in options:
        if opt.option_date <= settlement_date:
            continue
        opt_flows = _truncate_flows_for_option(cashflows, opt, coupon_rate, dc)
        if not opt_flows:
            continue
        y_opt = yield_to_maturity(
            settlement_date,
            opt_flows,
            target_clean_price,
            frequency,
            dc,
            coupon_rate=coupon_rate,
            face_value=face_value,
            tol=tol,
            ex_coupon_days=ex_coupon_days,
        )
        solved_options.append(
            OptionYield(
                option_date=opt.option_date,
                option_type=opt.option_type,
                strike_price=opt.strike_price,
                yield_value=y_opt,
            )
        )
        if opt.option_type == "call" and y_opt < worst_yield:
            worst_yield = y_opt
            worst_date = opt.option_date
            worst_type = "call"

    return YieldToWorstResult(
        yield_to_worst=worst_yield,
        worst_date=worst_date,
        worst_type=worst_type,
        yield_to_maturity=ytm,
        option_yields=tuple(solved_options),
    )
