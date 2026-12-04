"""Analytical and bump-and-reprice fixed-income risk metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondengine.cashflows import CashFlow
from bondengine.daycount import DayCountConvention
from bondengine.pricing import _period_times, price_from_yield
from bondengine.schedule import Frequency


@dataclass(frozen=True)
class RiskMetrics:
    """Interest-rate risk sensitivities for a bond at a given yield."""

    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


def analytical_risk(
    settlement_date: date,
    cashflows: list[CashFlow],
    annual_yield: Decimal,
    frequency: Frequency | int,
    day_count: DayCountConvention | str,
    ex_coupon_days: int = 0,
) -> RiskMetrics:
    """Compute Macaulay duration, modified duration, convexity, and DV01 analytically.

    Formulas (periodic compounding m):
        P       = sum CF_i * (1 + y/m)^(-t_i)
        D_mac   = sum((t_i / m) * PV_i) / P
        D_mod   = D_mac / (1 + y/m) = -(1 / P) * dP/dy
        Convex  = (1 / P) * sum((t_i / m) * ((t_i + 1) / m) * CF_i * (1 + y/m)^(-t_i - 2))
        DV01    = D_mod * P * 0.0001
    """
    freq = Frequency(frequency)
    dc = DayCountConvention(day_count)
    m = Decimal(1 if freq == Frequency.ZERO else freq.value)
    base = Decimal("1") + annual_yield / m
    if base <= Decimal("0"):
        raise ValueError("1 + y/m must be positive")

    future_flows = [cf for cf in cashflows if cf.payment_date > settlement_date]
    if not future_flows:
        return RiskMetrics(Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"))

    # Handle ex-coupon exclusion on the immediate next coupon if applicable
    from bondengine.pricing import is_ex_coupon

    ex_flag = is_ex_coupon(settlement_date, future_flows[0], ex_coupon_days)
    times = _period_times(settlement_date, future_flows, freq, dc)

    dirty = Decimal("0")
    weighted_t = Decimal("0")
    d2_sum = Decimal("0")

    for idx, (cf, t) in enumerate(zip(future_flows, times)):
        amount = cf.principal_amount if (idx == 0 and ex_flag) else cf.total_amount
        pv = amount * (base ** (-t))
        t_years = t / m
        dirty += pv
        weighted_t += t_years * pv
        d2_sum += t_years * ((t + Decimal("1")) / m) * amount * (base ** (-t - Decimal("2")))

    if dirty == Decimal("0"):
        return RiskMetrics(Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"))

    d_mac = weighted_t / dirty
    d_mod = d_mac / base
    convexity = d2_sum / dirty
    dv01 = d_mod * dirty * Decimal("0.0001")

    return RiskMetrics(
        macaulay_duration=d_mac,
        modified_duration=d_mod,
        convexity=convexity,
        dv01=dv01,
    )


def bump_and_reprice_risk(
    settlement_date: date,
    cashflows: list[CashFlow],
    annual_yield: Decimal,
    frequency: Frequency | int,
    day_count: DayCountConvention | str,
    coupon_rate: Decimal = Decimal("0"),
    face_value: Decimal = Decimal("100"),
    ex_coupon_days: int = 0,
    bump_bps: Decimal = Decimal("1"),
) -> RiskMetrics:
    """Compute duration, convexity, and DV01 via central-difference bump-and-reprice."""
    freq = Frequency(frequency)
    m = Decimal(1 if freq == Frequency.ZERO else freq.value)
    dy = bump_bps * Decimal("0.0001")

    p0 = price_from_yield(
        settlement_date, cashflows, annual_yield, freq, day_count, coupon_rate, face_value, ex_coupon_days
    ).dirty_price
    p_up = price_from_yield(
        settlement_date, cashflows, annual_yield + dy, freq, day_count, coupon_rate, face_value, ex_coupon_days
    ).dirty_price
    p_dn = price_from_yield(
        settlement_date, cashflows, annual_yield - dy, freq, day_count, coupon_rate, face_value, ex_coupon_days
    ).dirty_price

    if p0 == Decimal("0"):
        return RiskMetrics(Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"))

    dv01 = (p_dn - p_up) / (Decimal("2") * bump_bps)
    d_mod = (p_dn - p_up) / (Decimal("2") * p0 * dy)
    d_mac = d_mod * (Decimal("1") + annual_yield / m)
    convexity = (p_up + p_dn - Decimal("2") * p0) / (p0 * dy * dy)

    return RiskMetrics(
        macaulay_duration=d_mac,
        modified_duration=d_mod,
        convexity=convexity,
        dv01=dv01,
    )
