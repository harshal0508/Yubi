"""Phase 5 property-based invariants (Hypothesis) and adversarial edge-case suite."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest
from pydantic import ValidationError

from bondengine.calendar import BusinessDayConvention, IndianHolidayCalendar
from bondengine.cashflows import AmortizationType, generate_cashflows
from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.elasticity import fit_price_elasticity
from bondengine.fast import BatchBondInput, prepare_batch, price_batch_fast
from bondengine.models import parse_term_sheet_json, parse_term_sheets_csv
from bondengine.pricing import accrued_interest, price_from_yield
from bondengine.schedule import Frequency, StubType, generate_schedule
from bondengine.solver import yield_to_maturity


# Shared Hypothesis strategies (non-sample, wide coverage)
_issue_dates = st.dates(min_value=date(2020, 1, 1), max_value=date(2026, 12, 31))
_tenors_days = st.integers(min_value=90, max_value=365 * 10)
_frequencies = st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY])
_day_counts = st.sampled_from(list(DayCountConvention))
_stubs = st.sampled_from(list(StubType))
_amorts = st.sampled_from([AmortizationType.BULLET, AmortizationType.AMORTIZING_EQUAL])
_coupons = st.decimals(min_value=Decimal("0.005"), max_value=Decimal("0.18"), places=4)
_yields = st.decimals(min_value=Decimal("-0.04"), max_value=Decimal("0.20"), places=4)


@settings(derandomize=True, max_examples=50, deadline=None)
@given(
    issue=_issue_dates,
    tenor_days=_tenors_days,
    freq=_frequencies,
    dc=_day_counts,
    stub=_stubs,
    amort=_amorts,
    coupon=_coupons,
    yld=_yields,
    settle_frac=st.floats(min_value=0.0, max_value=0.85),
)
def test_invariant_round_trip_yield_price_yield(
    issue: date,
    tenor_days: int,
    freq: Frequency,
    dc: DayCountConvention,
    stub: StubType,
    amort: AmortizationType,
    coupon: Decimal,
    yld: Decimal,
    settle_frac: float,
) -> None:
    """Invariant 1: yield(price(y)) == y within 1e-7 across randomized schedules, stubs, and negative yields."""
    maturity = issue + timedelta(days=tenor_days)
    settle = issue + timedelta(days=int(tenor_days * settle_frac))
    sched = generate_schedule(issue, maturity, freq, stub, BusinessDayConvention.MODIFIED_FOLLOWING)
    flows = generate_cashflows(sched, coupon, dc, Decimal("100"), amort)
    if not any(cf.payment_date > settle for cf in flows):
        return

    res = price_from_yield(settle, flows, yld, freq, dc, coupon_rate=coupon)
    if res.clean_price <= Decimal("0"):
        return

    solved = yield_to_maturity(settle, flows, res.clean_price, freq, dc, coupon_rate=coupon)
    assert abs(solved - yld) < Decimal("1e-7")


@settings(derandomize=True, max_examples=50, deadline=None)
@given(
    issue=_issue_dates,
    tenor_days=_tenors_days,
    freq=_frequencies,
    dc=_day_counts,
    amort=_amorts,
    coupon=_coupons,
    y1=st.decimals(min_value=Decimal("-0.03"), max_value=Decimal("0.15"), places=4),
    dy=st.decimals(min_value=Decimal("0.0005"), max_value=Decimal("0.05"), places=4),
)
def test_invariant_price_strictly_decreasing_in_yield(
    issue: date,
    tenor_days: int,
    freq: Frequency,
    dc: DayCountConvention,
    amort: AmortizationType,
    coupon: Decimal,
    y1: Decimal,
    dy: Decimal,
) -> None:
    """Invariant 2: P(y1) > P(y1 + dy) strictly for all positive-cashflow bonds."""
    maturity = issue + timedelta(days=tenor_days)
    sched = generate_schedule(issue, maturity, freq, StubType.SHORT_FRONT, BusinessDayConvention.UNADJUSTED)
    flows = generate_cashflows(sched, coupon, dc, Decimal("100"), amort)
    p1 = price_from_yield(issue, flows, y1, freq, dc, coupon_rate=coupon)
    p2 = price_from_yield(issue, flows, y1 + dy, freq, dc, coupon_rate=coupon)
    assert p1.dirty_price > p2.dirty_price
    assert p1.clean_price > p2.clean_price


@settings(derandomize=True, max_examples=40, deadline=None)
@given(
    year=st.integers(min_value=2021, max_value=2026),
    month=st.integers(min_value=1, max_value=12),
    day=st.integers(min_value=1, max_value=28),
    years=st.integers(min_value=1, max_value=8),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]),
    dc=st.sampled_from([DayCountConvention.THIRTY_360_US, DayCountConvention.THIRTY_E_360]),
    rate=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("0.15"), places=4),
)
def test_invariant_par_bond_on_coupon_dates(
    year: int,
    month: int,
    day: int,
    years: int,
    freq: Frequency,
    dc: DayCountConvention,
    rate: Decimal,
) -> None:
    """Invariant 3: coupon == yield implies clean_price == 100 on every coupon date."""
    issue = date(year, month, day)
    maturity = date(year + years, month, day)
    sched = generate_schedule(issue, maturity, freq, StubType.SHORT_FRONT, BusinessDayConvention.UNADJUSTED)
    flows = generate_cashflows(sched, rate, dc, Decimal("100"), AmortizationType.BULLET)

    # Check issue date and every interior coupon date
    check_dates = [issue] + [p.accrual_end for p in sched[:-1]]
    for d in check_dates:
        res = price_from_yield(d, flows, rate, freq, dc, coupon_rate=rate)
        assert abs(res.clean_price - Decimal("100")) < Decimal("1e-9")
        assert res.accrued_interest == Decimal("0")


@settings(derandomize=True, max_examples=50, deadline=None)
@given(
    issue=_issue_dates,
    tenor_days=_tenors_days,
    freq=_frequencies,
    dc=_day_counts,
    amort=_amorts,
    coupon=_coupons,
    face=st.decimals(min_value=Decimal("50"), max_value=Decimal("10000"), places=2),
)
def test_invariant_principal_conservation(
    issue: date,
    tenor_days: int,
    freq: Frequency,
    dc: DayCountConvention,
    amort: AmortizationType,
    coupon: Decimal,
    face: Decimal,
) -> None:
    """Invariant 4: sum of principal repayments equals face_value exactly."""
    maturity = issue + timedelta(days=tenor_days)
    sched = generate_schedule(issue, maturity, freq, StubType.SHORT_FRONT, BusinessDayConvention.UNADJUSTED)
    flows = generate_cashflows(sched, coupon, dc, face, amort)
    assert sum(cf.principal_amount for cf in flows) == face
    assert flows[-1].remaining_notional == Decimal("0")


@settings(derandomize=True, max_examples=30, deadline=None)
@given(
    issue=_issue_dates,
    tenor_days=_tenors_days,
    freq=_frequencies,
    dc=_day_counts,
    coupon=_coupons,
    yld=_yields,
)
def test_invariant_fast_decimal_parity(
    issue: date,
    tenor_days: int,
    freq: Frequency,
    dc: DayCountConvention,
    coupon: Decimal,
    yld: Decimal,
) -> None:
    """Invariant 5: vectorized NumPy fast path matches Decimal golden reference within 1e-10."""
    maturity = issue + timedelta(days=tenor_days)
    settle = issue + timedelta(days=tenor_days // 4)
    sched = generate_schedule(issue, maturity, freq, StubType.SHORT_FRONT, BusinessDayConvention.MODIFIED_FOLLOWING)
    flows = generate_cashflows(sched, coupon, dc, Decimal("100"), AmortizationType.BULLET)

    ref = price_from_yield(settle, flows, yld, freq, dc, coupon_rate=coupon)
    batch = prepare_batch([BatchBondInput(settle, flows, freq, dc, coupon_rate=coupon)])
    fast = price_batch_fast(batch, np.array([float(yld)], dtype=np.float64))

    assert abs(float(ref.dirty_price) - fast.dirty_prices[0]) < 1e-10
    assert abs(float(ref.clean_price) - fast.clean_prices[0]) < 1e-10


# --- Explicit Edge-Case Tests ---


def test_edge_feb_29_and_month_end_31_to_30_rolls() -> None:
    # Feb 29 leap year to non-leap + back to leap year
    sched_feb = generate_schedule(
        date(2024, 2, 29),
        date(2028, 2, 29),
        Frequency.ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    assert [p.accrual_end for p in sched_feb] == [
        date(2025, 2, 28),
        date(2026, 2, 28),
        date(2027, 2, 28),
        date(2028, 2, 29),
    ]
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.ACT_ACT_ISDA) == (
        Decimal("307") / Decimal("366") + Decimal("58") / Decimal("365")
    )

    # Month-end 31st -> 30th -> 31st preservation
    sched_eom = generate_schedule(
        date(2025, 1, 31),
        date(2025, 10, 31),
        Frequency.QUARTERLY,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    assert [p.accrual_end for p in sched_eom] == [
        date(2025, 4, 30),
        date(2025, 7, 31),
        date(2025, 10, 31),
    ]


def test_edge_weekend_and_indian_holiday_rolls() -> None:
    cal = IndianHolidayCalendar()
    # 2025-10-02 is Gandhi Jayanti (Thursday) -> Following/Modified Following moves to Oct 3
    assert cal.adjust(date(2025, 10, 2), BusinessDayConvention.FOLLOWING) == date(2025, 10, 3)
    assert cal.adjust(date(2025, 10, 2), BusinessDayConvention.PRECEDING) == date(2025, 10, 1)
    # 2026-08-15 is Saturday + Independence Day -> Modified Following moves to Mon Aug 17
    assert cal.adjust(date(2026, 8, 15), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 8, 17)


def test_edge_zero_and_negative_yields() -> None:
    sched = generate_schedule(date(2025, 1, 15), date(2028, 1, 15), Frequency.SEMI_ANNUAL, StubType.SHORT_FRONT, BusinessDayConvention.UNADJUSTED)
    flows = generate_cashflows(sched, Decimal("0.06"), DayCountConvention.THIRTY_360_US)
    sum_flows = sum(cf.total_amount for cf in flows)

    p_zero = price_from_yield(date(2025, 1, 15), flows, Decimal("0"), Frequency.SEMI_ANNUAL, DayCountConvention.THIRTY_360_US, coupon_rate=Decimal("0.06"))
    assert p_zero.dirty_price == sum_flows

    p_neg = price_from_yield(date(2025, 1, 15), flows, Decimal("-0.02"), Frequency.SEMI_ANNUAL, DayCountConvention.THIRTY_360_US, coupon_rate=Decimal("0.06"))
    assert p_neg.dirty_price > sum_flows
    solved = yield_to_maturity(date(2025, 1, 15), flows, p_neg.clean_price, Frequency.SEMI_ANNUAL, DayCountConvention.THIRTY_360_US, coupon_rate=Decimal("0.06"))
    assert abs(solved - Decimal("-0.02")) < Decimal("1e-9")


def test_edge_maturity_within_one_day() -> None:
    sched = generate_schedule(date(2025, 1, 15), date(2026, 1, 15), Frequency.SEMI_ANNUAL, StubType.SHORT_FRONT, BusinessDayConvention.UNADJUSTED)
    flows = generate_cashflows(sched, Decimal("0.08"), DayCountConvention.ACT_365F)
    settle = date(2026, 1, 14)  # 1 day before maturity

    res = price_from_yield(settle, flows, Decimal("0.075"), Frequency.SEMI_ANNUAL, DayCountConvention.ACT_365F, coupon_rate=Decimal("0.08"))
    assert res.dirty_price > Decimal("100")
    solved = yield_to_maturity(settle, flows, res.clean_price, Frequency.SEMI_ANNUAL, DayCountConvention.ACT_365F, coupon_rate=Decimal("0.08"))
    assert abs(solved - Decimal("0.075")) < Decimal("1e-8")


def test_edge_settlement_on_coupon_date_and_inside_stub() -> None:
    # Long front stub: 2025-03-01 to 2027-01-15 semi-annual -> stub is [2025-03-01 .. 2026-01-15]
    sched = generate_schedule(date(2025, 3, 1), date(2027, 1, 15), Frequency.SEMI_ANNUAL, StubType.LONG_FRONT, BusinessDayConvention.UNADJUSTED)
    flows = generate_cashflows(sched, Decimal("0.08"), DayCountConvention.ACT_365F)

    # Inside stub (2025-08-01)
    ai_stub = accrued_interest(date(2025, 8, 1), flows, Decimal("0.08"), DayCountConvention.ACT_365F)
    assert ai_stub > Decimal("0")
    res_stub = price_from_yield(date(2025, 8, 1), flows, Decimal("0.085"), Frequency.SEMI_ANNUAL, DayCountConvention.ACT_365F, coupon_rate=Decimal("0.08"))
    solved_stub = yield_to_maturity(date(2025, 8, 1), flows, res_stub.clean_price, Frequency.SEMI_ANNUAL, DayCountConvention.ACT_365F, coupon_rate=Decimal("0.08"))
    assert abs(solved_stub - Decimal("0.085")) < Decimal("1e-9")

    # On coupon date (2026-01-15)
    ai_cpn = accrued_interest(date(2026, 1, 15), flows, Decimal("0.08"), DayCountConvention.ACT_365F)
    assert ai_cpn == Decimal("0")
    res_cpn = price_from_yield(date(2026, 1, 15), flows, Decimal("0.085"), Frequency.SEMI_ANNUAL, DayCountConvention.ACT_365F, coupon_rate=Decimal("0.08"))
    assert res_cpn.clean_price == res_cpn.dirty_price


def test_edge_malformed_inputs_and_empty_batch() -> None:
    with pytest.raises(ValidationError):
        parse_term_sheet_json('{"bond_id":"","issue_date":"2025-01-01","maturity_date":"2026-01-01","coupon_rate":"-0.01"}')
    with pytest.raises(ValueError):
        parse_term_sheets_csv("")
    with pytest.raises(ValueError):
        fit_price_elasticity([])

    empty_res = price_batch_fast(prepare_batch([]), [])
    assert empty_res.dirty_prices.shape == (0,)
