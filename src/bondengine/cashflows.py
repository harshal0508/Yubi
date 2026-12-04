"""Cash-flow generation for bullet, amortizing, coupon, and zero-coupon bonds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.schedule import CouponPeriod


class AmortizationType(str, Enum):
    """Principal repayment structure."""

    BULLET = "bullet"
    AMORTIZING_EQUAL = "amortizing_equal"
    ZERO_COUPON = "zero_coupon"


@dataclass(frozen=True)
class CashFlow:
    """Single scheduled bond cash flow."""

    payment_date: date
    accrual_start: date
    accrual_end: date
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    remaining_notional: Decimal
    year_fraction: Decimal


def generate_cashflows(
    schedule: list[CouponPeriod],
    coupon_rate: Decimal,
    day_count: DayCountConvention | str,
    face_value: Decimal = Decimal("100"),
    amortization: AmortizationType | str = AmortizationType.BULLET,
) -> list[CashFlow]:
    """Generate deterministic Decimal cash flows from a coupon schedule.

    Invariant:
        sum(cf.principal_amount for cf in flows) == face_value
    """
    if not schedule:
        raise ValueError("schedule must not be empty")
    if face_value <= Decimal(0):
        raise ValueError("face_value must be positive")
    if coupon_rate < Decimal(0):
        raise ValueError("coupon_rate must be non-negative")

    amort = AmortizationType(amortization)
    dc = DayCountConvention(day_count)
    n = len(schedule)

    if amort == AmortizationType.ZERO_COUPON:
        last = schedule[-1]
        alpha = year_fraction(schedule[0].accrual_start, last.accrual_end, dc)
        return [
            CashFlow(
                payment_date=last.payment_date,
                accrual_start=schedule[0].accrual_start,
                accrual_end=last.accrual_end,
                coupon_amount=Decimal("0"),
                principal_amount=face_value,
                total_amount=face_value,
                remaining_notional=Decimal("0"),
                year_fraction=alpha,
            )
        ]

    flows: list[CashFlow] = []
    remaining = face_value
    equal_principal = (face_value / Decimal(n)) if amort == AmortizationType.AMORTIZING_EQUAL else Decimal("0")

    for idx, period in enumerate(schedule):
        is_last = idx == n - 1
        alpha = year_fraction(period.accrual_start, period.accrual_end, dc)
        coupon = remaining * coupon_rate * alpha

        if amort == AmortizationType.BULLET:
            principal = face_value if is_last else Decimal("0")
        else:  # AMORTIZING_EQUAL: final period absorbs any division remainder
            principal = remaining if is_last else equal_principal

        new_remaining = remaining - principal
        flows.append(
            CashFlow(
                payment_date=period.payment_date,
                accrual_start=period.accrual_start,
                accrual_end=period.accrual_end,
                coupon_amount=coupon,
                principal_amount=principal,
                total_amount=coupon + principal,
                remaining_notional=new_remaining,
                year_fraction=alpha,
            )
        )
        remaining = new_remaining

    return flows
