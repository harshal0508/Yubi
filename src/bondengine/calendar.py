"""Business-day conventions and a configurable Indian holiday calendar."""

from __future__ import annotations

from datetime import date, timedelta
from enum import Enum
from typing import Iterable


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment rules."""

    UNADJUSTED = "Unadjusted"
    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"


# Major fixed-date Indian national/market holidays (month, day)
_FIXED_INDIAN_HOLIDAYS: tuple[tuple[int, int], ...] = (
    (1, 26),   # Republic Day
    (5, 1),    # Maharashtra Day / May Day
    (8, 15),   # Independence Day
    (10, 2),   # Gandhi Jayanti
    (12, 25),  # Christmas Day
)

# Representative variable-date NSE/RBI market holidays (2024-2027)
_SAMPLE_VARIABLE_INDIAN_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2024, 3, 25),   # Holi
        date(2024, 3, 29),   # Good Friday
        date(2024, 4, 11),   # Id-Ul-Fitr
        date(2024, 11, 1),   # Diwali Laxmi Pujan
        date(2025, 3, 14),   # Holi
        date(2025, 3, 31),   # Id-Ul-Fitr
        date(2025, 4, 18),   # Good Friday
        date(2025, 10, 21),  # Diwali Laxmi Pujan
        date(2026, 3, 3),    # Holi
        date(2026, 4, 3),    # Good Friday
        date(2026, 11, 8),   # Diwali Laxmi Pujan
        date(2027, 3, 22),   # Holi
        date(2027, 3, 26),   # Good Friday
        date(2027, 10, 29),  # Diwali Laxmi Pujan
    }
)


class IndianHolidayCalendar:
    """Indian fixed-income business-day calendar (weekends + national/market holidays)."""

    def __init__(
        self,
        extra_holidays: Iterable[date] | None = None,
        include_default_variable: bool = True,
    ) -> None:
        self._holidays: set[date] = set(_SAMPLE_VARIABLE_INDIAN_HOLIDAYS) if include_default_variable else set()
        if extra_holidays is not None:
            self._holidays.update(extra_holidays)

    def is_weekend(self, d: date) -> bool:
        """Return True for Saturday (5) or Sunday (6)."""
        return d.weekday() >= 5

    def is_holiday(self, d: date) -> bool:
        """Return True if date matches a fixed or configured Indian market holiday."""
        if (d.month, d.day) in _FIXED_INDIAN_HOLIDAYS:
            return True
        return d in self._holidays

    def is_business_day(self, d: date) -> bool:
        """Return True if date is neither a weekend nor a holiday."""
        return not (self.is_weekend(d) or self.is_holiday(d))

    def adjust(
        self,
        d: date,
        convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    ) -> date:
        """Adjust a date according to the specified business-day convention."""
        conv = BusinessDayConvention(convention)
        if conv == BusinessDayConvention.UNADJUSTED:
            return d

        if conv == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if conv == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        # Modified Following: Following unless it crosses into the next month, then Preceding.
        following = self.adjust(d, BusinessDayConvention.FOLLOWING)
        if following.month != d.month:
            return self.adjust(d, BusinessDayConvention.PRECEDING)
        return following

    def add_business_days(self, d: date, n: int) -> date:
        """Shift date by `n` business days (positive forward, negative backward)."""
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur
