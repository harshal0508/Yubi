"""Golden-reference Decimal bond pricing: dirty price, accrued interest, clean price."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal

from bondengine.calendar import IndianHolidayCalendar
from bondengine.cashflows import CashFlow
from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.elasticity import ElasticityEstimate
from bondengine.schedule import Frequency


@dataclass(frozen=True)
class PriceResult:
    """Bond valuation output in Decimal precision."""

    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    yield_to_maturity: Decimal | None = None
    elasticity: ElasticityEstimate | None = None


def with_elasticity(result: PriceResult, elasticity: ElasticityEstimate) -> PriceResult:
    """Return a copy of PriceResult with an attached ElasticityEstimate."""
    return replace(result, elasticity=elasticity)


def resolve_settlement_date(
    trade_date: date,
    settlement_lag_days: int = 1,
    cal: IndianHolidayCalendar | None = None,
) -> date:
    """Resolve settlement date from trade date using T+N business days."""
    holiday_cal = cal if cal is not None else IndianHolidayCalendar()
    return holiday_cal.add_business_days(trade_date, settlement_lag_days)


def is_ex_coupon(
    settlement_date: date,
    cf: CashFlow,
    ex_coupon_days: int = 0,
) -> bool:
    """Return True if settlement_date falls in the ex-coupon window before cf.payment_date."""
    if ex_coupon_days <= 0:
        return False
    ex_date = cf.payment_date - timedelta(days=ex_coupon_days)
    return ex_date <= settlement_date < cf.payment_date


def accrued_interest(
    settlement_date: date,
    cashflows: list[CashFlow],
    coupon_rate: Decimal,
    day_count: DayCountConvention | str,
    face_value: Decimal = Decimal("100"),
    ex_coupon_days: int = 0,
    return_ex_flag: bool = False,
) -> Decimal | tuple[Decimal, bool]:
    """Compute accrued interest on `settlement_date` using the active period's notional.

    Formula:
        - Cum-coupon: AI = notional * coupon_rate * year_fraction(accrual_start, settlement_date, dc)
        - Ex-coupon:  AI = -notional * coupon_rate * year_fraction(settlement_date, accrual_end, dc)
    Returns 0 on coupon/accrual start dates, on/after maturity, or for zero-coupon flows.
    """
    if not cashflows or coupon_rate == Decimal(0):
        return (Decimal("0"), False) if return_ex_flag else Decimal("0")

    dc = DayCountConvention(day_count)
    if all(cf.coupon_amount == Decimal(0) for cf in cashflows):
        return (Decimal("0"), False) if return_ex_flag else Decimal("0")

    for cf in cashflows:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            notional = cf.remaining_notional + cf.principal_amount
            if is_ex_coupon(settlement_date, cf, ex_coupon_days):
                rem_alpha = year_fraction(settlement_date, cf.accrual_end, dc)
                ai = -notional * coupon_rate * rem_alpha
                return (ai, True) if return_ex_flag else ai
            if settlement_date == cf.accrual_start:
                return (Decimal("0"), False) if return_ex_flag else Decimal("0")
            alpha = year_fraction(cf.accrual_start, settlement_date, dc)
            ai = notional * coupon_rate * alpha
            return (ai, False) if return_ex_flag else ai

    return (Decimal("0"), False) if return_ex_flag else Decimal("0")


def _period_times(
    settlement_date: date,
    future_flows: list[CashFlow],
    frequency: Frequency,
    day_count: DayCountConvention,
) -> list[Decimal]:
    """Compute compounding period exponents t_i (in periods of length 1/m) for future cash flows."""
    if frequency == Frequency.ZERO:
        return [year_fraction(settlement_date, cf.accrual_end, day_count) for cf in future_flows]

    first = future_flows[0]
    if settlement_date <= first.accrual_start:
        # Settling prior to or on the start of the first future period (e.g. on a coupon date)
        full_alpha = year_fraction(first.accrual_start, first.accrual_end, day_count)
        if settlement_date == first.accrual_start:
            f = Decimal("1")
        else:
            pre_alpha = year_fraction(settlement_date, first.accrual_start, day_count)
            f = Decimal("1") + (pre_alpha / full_alpha if full_alpha > 0 else Decimal("0"))
    else:
        full_alpha = year_fraction(first.accrual_start, first.accrual_end, day_count)
        rem_alpha = year_fraction(settlement_date, first.accrual_end, day_count)
        f = rem_alpha / full_alpha if full_alpha > 0 else Decimal("1")

    return [f + Decimal(idx) for idx in range(len(future_flows))]


def price_from_yield(
    settlement_date: date,
    cashflows: list[CashFlow],
    annual_yield: Decimal,
    frequency: Frequency | int,
    day_count: DayCountConvention | str,
    coupon_rate: Decimal = Decimal("0"),
    face_value: Decimal = Decimal("100"),
    ex_coupon_days: int = 0,
) -> PriceResult:
    """Price a bond from its annualized yield-to-maturity using street-convention discounting.

    Formula:
        P_dirty = sum_{i} CF_i / (1 + y / m)^{t_i}
        P_clean = P_dirty - accrued_interest
    where m is compounding periods per year (1 for zero-coupon) and t_i is in coupon periods.
    """
    freq = Frequency(frequency)
    dc = DayCountConvention(day_count)
    m = Decimal(1 if freq == Frequency.ZERO else freq.value)

    if Decimal("1") + annual_yield / m <= Decimal("0"):
        raise ValueError(f"Yield ({annual_yield}) cannot be <= -{m} (1 + y/m <= 0)")

    future_flows = [cf for cf in cashflows if cf.payment_date > settlement_date]
    if not future_flows:
        return PriceResult(
            dirty_price=Decimal("0"),
            clean_price=Decimal("0"),
            accrued_interest=Decimal("0"),
            yield_to_maturity=annual_yield,
        )

    ai, ex_flag = accrued_interest(
        settlement_date,
        cashflows,
        coupon_rate,
        dc,
        face_value,
        ex_coupon_days=ex_coupon_days,
        return_ex_flag=True,
    )

    times = _period_times(settlement_date, future_flows, freq, dc)
    base = Decimal("1") + annual_yield / m

    dirty = Decimal("0")
    for idx, (cf, t) in enumerate(zip(future_flows, times)):
        amount = cf.principal_amount if (idx == 0 and ex_flag) else cf.total_amount
        df = base ** (-t)
        dirty += amount * df

    clean = dirty - ai
    return PriceResult(
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=ai,
        yield_to_maturity=annual_yield,
    )
