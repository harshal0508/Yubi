"""Day-count convention implementations returning exact Decimal year fractions."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal
from enum import Enum


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT (ISDA)"


def _last_day_of_month(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == _last_day_of_month(d.year, 2)


def _validate_dates(start: date, end: date) -> None:
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start})")


def thirty_360_us(start: date, end: date) -> Decimal:
    """Compute 30/360 US (ISDA / SIA Bond Basis) year fraction.

    Formula:
        (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360
    Rules:
        - If start and end are both the last day of February, d2 = 30.
        - If start is the last day of February, d1 = 30.
        - If d2 == 31 and d1 in (30, 31), d2 = 30.
        - If d1 == 31, d1 = 30.
    """
    _validate_dates(start, end)
    if start == end:
        return Decimal(0)

    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if _is_last_day_of_feb(start):
        if _is_last_day_of_feb(end):
            d2 = 30
        d1 = 30

    if d2 == 31 and d1 in (30, 31):
        d2 = 30
    if d1 == 31:
        d1 = 30

    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return Decimal(days) / Decimal(360)


def thirty_e_360(start: date, end: date) -> Decimal:
    """Compute 30E/360 (Eurobond Basis, ISDA 2006 Section 4.16(g)) year fraction.

    Formula:
        (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360
    Rules:
        - If d1 == 31, d1 = 30.
        - If d2 == 31, d2 = 30.
    """
    _validate_dates(start, end)
    if start == end:
        return Decimal(0)

    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day

    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Decimal(days) / Decimal(360)


def act_360(start: date, end: date) -> Decimal:
    """Compute ACT/360 year fraction: (end - start).days / 360."""
    _validate_dates(start, end)
    if start == end:
        return Decimal(0)
    return Decimal((end - start).days) / Decimal(360)


def act_365f(start: date, end: date) -> Decimal:
    """Compute ACT/365 Fixed year fraction: (end - start).days / 365."""
    _validate_dates(start, end)
    if start == end:
        return Decimal(0)
    return Decimal((end - start).days) / Decimal(365)


def act_act_isda(start: date, end: date) -> Decimal:
    """Compute ACT/ACT (ISDA) year fraction split across calendar years.

    Formula:
        sum_{y=y1..y2} (days_in_year_y / (366 if isleap(y) else 365))
    """
    _validate_dates(start, end)
    if start == end:
        return Decimal(0)

    total = Decimal(0)
    for year in range(start.year, end.year + 1):
        period_start = max(start, date(year, 1, 1))
        period_end = min(end, date(year + 1, 1, 1))
        days_in_period = (period_end - period_start).days
        if days_in_period > 0:
            days_in_year = 366 if calendar.isleap(year) else 365
            total += Decimal(days_in_period) / Decimal(days_in_year)
    return total


_DISPATCH = {
    DayCountConvention.THIRTY_360_US: thirty_360_us,
    DayCountConvention.THIRTY_E_360: thirty_e_360,
    DayCountConvention.ACT_360: act_360,
    DayCountConvention.ACT_365F: act_365f,
    DayCountConvention.ACT_ACT_ISDA: act_act_isda,
}


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
) -> Decimal:
    """Dispatch to the requested day-count convention and return a Decimal fraction."""
    conv = DayCountConvention(convention)
    return _DISPATCH[conv](start, end)
