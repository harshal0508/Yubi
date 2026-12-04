"""Yield curve construction (G-sec + credit spread) with linear and log-linear interpolation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal, Sequence

from bondengine.cashflows import CashFlow
from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.pricing import PriceResult, accrued_interest


class YieldCurve:
    """Zero-coupon yield curve with linear or log-linear discount-factor interpolation."""

    def __init__(
        self,
        points: Sequence[tuple[Decimal, Decimal]],
        interpolation: Literal["linear", "log_linear"] = "linear",
    ) -> None:
        if not points:
            raise ValueError("YieldCurve requires at least one (tenor_years, zero_rate) point")
        sorted_pts = sorted((Decimal(t), Decimal(r)) for t, r in points)
        tenors = [t for t, _ in sorted_pts]
        if any(t <= Decimal("0") for t in tenors):
            raise ValueError("All curve tenors must be positive")
        if len(set(tenors)) != len(tenors):
            raise ValueError("Duplicate tenors are not allowed in YieldCurve")
        if interpolation not in ("linear", "log_linear"):
            raise ValueError(f"Unsupported interpolation: {interpolation!r}")

        self.tenors: list[Decimal] = tenors
        self.rates: list[Decimal] = [r for _, r in sorted_pts]
        self.interpolation = interpolation

    def zero_rate(self, t_years: Decimal) -> Decimal:
        """Interpolate continuous zero rate at `t_years` with flat endpoint extrapolation."""
        if t_years <= Decimal("0"):
            return self.rates[0]
        if t_years <= self.tenors[0]:
            return self.rates[0]
        if t_years >= self.tenors[-1]:
            return self.rates[-1]

        for idx in range(len(self.tenors) - 1):
            t0, t1 = self.tenors[idx], self.tenors[idx + 1]
            if t0 <= t_years <= t1:
                r0, r1 = self.rates[idx], self.rates[idx + 1]
                w = (t_years - t0) / (t1 - t0)
                if self.interpolation == "linear":
                    return r0 + w * (r1 - r0)
                # Log-linear on discount factor DF(t) = exp(-r * t):
                # ln DF(t) = -r(t)*t is linearly interpolated between -r0*t0 and -r1*t1
                ln_df0 = -r0 * t0
                ln_df1 = -r1 * t1
                ln_df = ln_df0 + w * (ln_df1 - ln_df0)
                return -ln_df / t_years

        return self.rates[-1]

    def discount_factor(self, t_years: Decimal, credit_spread: Decimal = Decimal("0")) -> Decimal:
        """Compute continuous discount factor exp(-(r(t) + credit_spread) * t)."""
        if t_years <= Decimal("0"):
            return Decimal("1")
        total_rate = self.zero_rate(t_years) + credit_spread
        return (-total_rate * t_years).exp()


def price_on_curve(
    settlement_date: date,
    cashflows: list[CashFlow],
    curve: YieldCurve,
    day_count: DayCountConvention | str,
    credit_spread: Decimal = Decimal("0"),
    coupon_rate: Decimal = Decimal("0"),
    face_value: Decimal = Decimal("100"),
    ex_coupon_days: int = 0,
) -> PriceResult:
    """Price a bond by discounting future cash flows on a G-sec curve + credit spread."""
    dc = DayCountConvention(day_count)
    ai, is_ex = accrued_interest(
        settlement_date,
        cashflows,
        coupon_rate,
        dc,
        face_value,
        ex_coupon_days=ex_coupon_days,
        return_ex_flag=True,
    )

    future_flows = [cf for cf in cashflows if cf.payment_date > settlement_date]
    if not future_flows:
        return PriceResult(dirty_price=Decimal("0"), clean_price=Decimal("0"), accrued_interest=Decimal("0"))

    dirty = Decimal("0")
    for idx, cf in enumerate(future_flows):
        amount = cf.principal_amount if (idx == 0 and is_ex) else cf.total_amount
        t = year_fraction(settlement_date, cf.payment_date, dc)
        dirty += amount * curve.discount_factor(t, credit_spread)

    return PriceResult(
        dirty_price=dirty,
        clean_price=dirty - ai,
        accrued_interest=ai,
        yield_to_maturity=None,
    )
