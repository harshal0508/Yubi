"""Unit tests for Indian holiday calendar, coupon schedules, and cash-flow invariants."""

from datetime import date
from decimal import Decimal

from bondengine.calendar import BusinessDayConvention, IndianHolidayCalendar
from bondengine.cashflows import AmortizationType, generate_cashflows
from bondengine.daycount import DayCountConvention
from bondengine.schedule import Frequency, StubType, generate_schedule


def test_indian_holiday_calendar_and_rolls() -> None:
    cal = IndianHolidayCalendar()
    # 2025-01-26 is Republic Day (and Sunday); 2025-01-27 is Monday
    assert not cal.is_business_day(date(2025, 1, 26))
    assert cal.adjust(date(2025, 1, 26), BusinessDayConvention.FOLLOWING) == date(2025, 1, 27)

    # 2025-08-15 is Independence Day (Friday) -> Modified Following moves to Monday 2025-08-18
    assert not cal.is_business_day(date(2025, 8, 15))
    assert cal.adjust(date(2025, 8, 15), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 8, 18)

    # Month-end weekend: 2025-05-31 is Saturday -> Following is 2025-06-02 (next month),
    # so Modified Following rolls back to Friday 2025-05-30.
    assert cal.adjust(date(2025, 5, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 5, 30)
    assert cal.adjust(date(2025, 5, 31), BusinessDayConvention.PRECEDING) == date(2025, 5, 30)


def test_schedule_frequencies_and_stubs() -> None:
    # Exact 2Y quarterly = 8 periods
    sched = generate_schedule(
        date(2025, 1, 15),
        date(2027, 1, 15),
        Frequency.QUARTERLY,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    assert len(sched) == 8
    assert all(not p.is_stub for p in sched)

    # Short front stub: 2025-02-01 to 2026-01-15 semi-annual -> [2025-02-01..2025-07-15], [2025-07-15..2026-01-15]
    short_front = generate_schedule(
        date(2025, 2, 1),
        date(2026, 1, 15),
        Frequency.SEMI_ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    assert len(short_front) == 2
    assert short_front[0].is_stub is True
    assert short_front[0].accrual_end == date(2025, 7, 15)

    # Long front stub: 2025-05-01 to 2027-01-15 semi-annual -> first period merges [2025-05-01..2026-01-15]
    long_front = generate_schedule(
        date(2025, 5, 1),
        date(2027, 1, 15),
        Frequency.SEMI_ANNUAL,
        StubType.LONG_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    assert len(long_front) == 3
    assert long_front[0].is_stub is True
    assert long_front[0].accrual_end == date(2026, 1, 15)


def test_schedule_month_end_and_leap_day() -> None:
    sched = generate_schedule(
        date(2024, 2, 29),
        date(2026, 2, 28),
        Frequency.ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    assert len(sched) == 2
    assert sched[0].accrual_start == date(2024, 2, 29)
    assert sched[0].accrual_end == date(2025, 2, 28)
    assert sched[1].accrual_end == date(2026, 2, 28)


def test_cashflows_principal_conservation() -> None:
    sched = generate_schedule(
        date(2025, 1, 15),
        date(2026, 7, 15),
        Frequency.SEMI_ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    face = Decimal("100")
    for amort in (AmortizationType.BULLET, AmortizationType.AMORTIZING_EQUAL, AmortizationType.ZERO_COUPON):
        flows = generate_cashflows(sched, Decimal("0.08"), DayCountConvention.THIRTY_360_US, face, amort)
        assert sum(cf.principal_amount for cf in flows) == face
        assert flows[-1].remaining_notional == Decimal("0")
