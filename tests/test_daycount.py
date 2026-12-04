"""Unit tests for all five day-count conventions and edge cases."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.daycount import (
    DayCountConvention,
    act_360,
    act_365f,
    act_act_isda,
    thirty_360_us,
    thirty_e_360,
    year_fraction,
)


def test_thirty_360_us_standard_and_feb_rules() -> None:
    assert thirty_360_us(date(2025, 1, 15), date(2025, 7, 15)) == Decimal("0.5")
    # Feb 28 (non-leap) to Feb 28 (non-leap) -> 1.0
    assert thirty_360_us(date(2025, 2, 28), date(2026, 2, 28)) == Decimal("1")
    # Feb 29 (leap) to Mar 31 -> d1 becomes 30, d2 becomes 30 -> 30/360
    assert thirty_360_us(date(2024, 2, 29), date(2024, 3, 31)) == Decimal("30") / Decimal("360")
    # Jan 31 to Mar 31 -> d1=30, d2=30 -> 60/360
    assert thirty_360_us(date(2025, 1, 31), date(2025, 3, 31)) == Decimal("60") / Decimal("360")


def test_thirty_e_360_rules() -> None:
    assert thirty_e_360(date(2025, 1, 31), date(2025, 3, 31)) == Decimal("60") / Decimal("360")
    # Feb 28 to Mar 31: d1 stays 28, d2 becomes 30 -> 32/360
    assert thirty_e_360(date(2025, 2, 28), date(2025, 3, 31)) == Decimal("32") / Decimal("360")


def test_act_360_and_act_365f() -> None:
    d1, d2 = date(2025, 1, 1), date(2025, 7, 2)  # 182 days
    assert act_360(d1, d2) == Decimal("182") / Decimal("360")
    assert act_365f(d1, d2) == Decimal("182") / Decimal("365")


def test_act_act_isda_leap_boundary() -> None:
    # 2024 is leap (366), 2025 is non-leap (365)
    # 2024-07-01 to 2025-07-01: 184 days in 2024 + 181 days in 2025
    expected = Decimal("184") / Decimal("366") + Decimal("181") / Decimal("365")
    assert act_act_isda(date(2024, 7, 1), date(2025, 7, 1)) == expected
    # Full leap year 2024-01-01 to 2025-01-01 == 1
    assert act_act_isda(date(2024, 1, 1), date(2025, 1, 1)) == Decimal("1")


def test_daycount_zero_and_invalid_order() -> None:
    d = date(2025, 6, 15)
    for conv in DayCountConvention:
        assert year_fraction(d, d, conv) == Decimal("0")
        with pytest.raises(ValueError):
            year_fraction(date(2025, 6, 16), d, conv)
