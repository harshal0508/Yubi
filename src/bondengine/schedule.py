"""Coupon schedule generation supporting frequencies, stubs, and month-end rolls."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from enum import Enum

from bondengine.calendar import BusinessDayConvention, IndianHolidayCalendar


class Frequency(int, Enum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months_per_period(self) -> int:
        if self == Frequency.ZERO:
            return 0
        return 12 // self.value


class StubType(str, Enum):
    """Stub placement and length rules when issue-to-maturity is not an integer multiple."""

    SHORT_FRONT = "short_front"
    LONG_FRONT = "long_front"
    SHORT_BACK = "short_back"
    LONG_BACK = "long_back"


@dataclass(frozen=True)
class CouponPeriod:
    """Single accrual and payment period in a bond schedule."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool = False


def _add_months(anchor_date: date, months: int, anchor_day: int, preserve_eom: bool) -> date:
    """Shift a date by `months` while preserving month-end or anchor day-of-month."""
    total_months = (anchor_date.year * 12 + (anchor_date.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    last_day = calendar.monthrange(target_year, target_month)[1]
    target_day = last_day if preserve_eom else min(anchor_day, last_day)
    return date(target_year, target_month, target_day)


def _is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: Frequency | int = Frequency.SEMI_ANNUAL,
    stub: StubType | str = StubType.SHORT_FRONT,
    business_day_convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    cal: IndianHolidayCalendar | None = None,
    adjust_accrual_dates: bool = False,
) -> list[CouponPeriod]:
    """Generate an ordered list of CouponPeriod entries from issue_date to maturity_date.

    Convention:
        - Front stubs roll backward from maturity_date; back stubs roll forward from issue_date.
        - Month-end dates (e.g. Feb 28/29, Apr 30, Jul 31) preserve month-end on rolls.
        - Payment dates are adjusted via `business_day_convention` using `cal`.
    """
    if maturity_date <= issue_date:
        raise ValueError(f"maturity_date ({maturity_date}) must be after issue_date ({issue_date})")

    freq = Frequency(frequency)
    stub_type = StubType(stub)
    bdc = BusinessDayConvention(business_day_convention)
    holiday_cal = cal if cal is not None else IndianHolidayCalendar()

    if freq == Frequency.ZERO:
        adj_start = holiday_cal.adjust(issue_date, bdc) if adjust_accrual_dates else issue_date
        adj_end = holiday_cal.adjust(maturity_date, bdc) if adjust_accrual_dates else maturity_date
        pay_date = holiday_cal.adjust(maturity_date, bdc)
        return [CouponPeriod(accrual_start=adj_start, accrual_end=adj_end, payment_date=pay_date, is_stub=False)]

    step = freq.months_per_period

    if stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        anchor_day = maturity_date.day
        preserve_eom = _is_month_end(maturity_date)
        dates: list[date] = [maturity_date]
        k = 1
        while True:
            prev_date = _add_months(maturity_date, -k * step, anchor_day, preserve_eom)
            if prev_date <= issue_date:
                break
            dates.append(prev_date)
            k += 1
        dates.reverse()

        has_stub = dates[0] != issue_date and _add_months(maturity_date, -k * step, anchor_day, preserve_eom) < issue_date
        if dates[0] > issue_date:
            if stub_type == StubType.LONG_FRONT and len(dates) >= 2:
                # Merge the partial front period with the first full period
                dates = [issue_date] + dates[1:]
                first_is_stub = True
            else:
                dates = [issue_date] + dates
                first_is_stub = has_stub
        else:
            first_is_stub = False

        periods: list[CouponPeriod] = []
        for idx in range(len(dates) - 1):
            raw_start, raw_end = dates[idx], dates[idx + 1]
            acc_start = holiday_cal.adjust(raw_start, bdc) if adjust_accrual_dates else raw_start
            acc_end = holiday_cal.adjust(raw_end, bdc) if adjust_accrual_dates else raw_end
            pay = holiday_cal.adjust(raw_end, bdc)
            periods.append(
                CouponPeriod(
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    payment_date=pay,
                    is_stub=(idx == 0 and first_is_stub),
                )
            )
        return periods

    # Back stub: roll forward from issue_date
    anchor_day = issue_date.day
    preserve_eom = _is_month_end(issue_date)
    dates = [issue_date]
    k = 1
    while True:
        next_date = _add_months(issue_date, k * step, anchor_day, preserve_eom)
        if next_date >= maturity_date:
            break
        dates.append(next_date)
        k += 1

    exact_match = _add_months(issue_date, k * step, anchor_day, preserve_eom) == maturity_date
    if stub_type == StubType.LONG_BACK and not exact_match and len(dates) >= 2:
        dates = dates[:-1] + [maturity_date]
        last_is_stub = True
    else:
        dates = dates + [maturity_date]
        last_is_stub = not exact_match

    periods = []
    last_idx = len(dates) - 2
    for idx in range(len(dates) - 1):
        raw_start, raw_end = dates[idx], dates[idx + 1]
        acc_start = holiday_cal.adjust(raw_start, bdc) if adjust_accrual_dates else raw_start
        acc_end = holiday_cal.adjust(raw_end, bdc) if adjust_accrual_dates else raw_end
        pay = holiday_cal.adjust(raw_end, bdc)
        periods.append(
            CouponPeriod(
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay,
                is_stub=(idx == last_idx and last_is_stub),
            )
        )
    return periods
