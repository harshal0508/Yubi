"""Independent hand-calculated bond pricing tests and YTM solver tests."""

from datetime import date
from decimal import Decimal

from bondengine.calendar import BusinessDayConvention
from bondengine.cashflows import AmortizationType, generate_cashflows
from bondengine.daycount import DayCountConvention
from bondengine.pricing import price_from_yield
from bondengine.schedule import Frequency, StubType, generate_schedule
from bondengine.solver import yield_to_maturity


def test_hand_calc_bond_1_semiannual_30_360() -> None:
    """Hand calculation #1:
    2Y semi-annual bullet bond, 8% coupon, 30/360 US, priced on issue date at 6% yield.
    Coupons = 4.0 each at t = 1, 2, 3, 4; Principal = 100 at t = 4; r = 0.03.
    PV = 4 * (1 - 1.03^-4) / 0.03 + 100 * 1.03^-4 = 103.7170984027...
    """
    sched = generate_schedule(
        date(2025, 1, 15),
        date(2027, 1, 15),
        Frequency.SEMI_ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cashflows(sched, Decimal("0.08"), DayCountConvention.THIRTY_360_US)
    res = price_from_yield(
        date(2025, 1, 15),
        flows,
        Decimal("0.06"),
        Frequency.SEMI_ANNUAL,
        DayCountConvention.THIRTY_360_US,
        coupon_rate=Decimal("0.08"),
    )
    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - Decimal("103.7170984027")) < Decimal("1e-7")

    solved_y = yield_to_maturity(
        date(2025, 1, 15),
        flows,
        res.clean_price,
        Frequency.SEMI_ANNUAL,
        DayCountConvention.THIRTY_360_US,
        coupon_rate=Decimal("0.08"),
    )
    assert abs(solved_y - Decimal("0.06")) < Decimal("1e-9")


def test_hand_calc_bond_2_annual_midperiod_30e_360() -> None:
    """Hand calculation #2:
    2Y annual bullet bond, 10% coupon, 30E/360, settled 6 months into year 1 at 8% yield.
    AI = 100 * 0.10 * 0.5 = 5.0
    Dirty = 10 / 1.08^0.5 + 110 / 1.08^1.5 = 9.6225044865 + 98.0069901402 = 107.6294946267
    Clean = 107.6294946267 - 5.0 = 102.6294946267
    """
    sched = generate_schedule(
        date(2024, 3, 1),
        date(2026, 3, 1),
        Frequency.ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cashflows(sched, Decimal("0.10"), DayCountConvention.THIRTY_E_360)
    res = price_from_yield(
        date(2024, 9, 1),
        flows,
        Decimal("0.08"),
        Frequency.ANNUAL,
        DayCountConvention.THIRTY_E_360,
        coupon_rate=Decimal("0.10"),
    )
    assert res.accrued_interest == Decimal("5.0")
    assert abs(res.dirty_price - Decimal("107.6294946267")) < Decimal("1e-7")
    assert abs(res.clean_price - Decimal("102.6294946267")) < Decimal("1e-7")

    solved_y = yield_to_maturity(
        date(2024, 9, 1),
        flows,
        res.clean_price,
        Frequency.ANNUAL,
        DayCountConvention.THIRTY_E_360,
        coupon_rate=Decimal("0.10"),
    )
    assert abs(solved_y - Decimal("0.08")) < Decimal("1e-9")


def test_hand_calc_bond_3_zero_coupon_act_365f() -> None:
    """Hand calculation #3:
    Zero-coupon bond maturing 2027-01-01, settled 2025-07-02 (548 days remaining).
    ACT/365F: t = 548 / 365 = 1.5013698630136987; yield = 7.5%.
    PV = 100 * 1.075 ** (-548 / 365) = 89.70860582...
    """
    sched = generate_schedule(
        date(2025, 1, 1),
        date(2027, 1, 1),
        Frequency.ZERO,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cashflows(
        sched,
        Decimal("0"),
        DayCountConvention.ACT_365F,
        amortization=AmortizationType.ZERO_COUPON,
    )
    res = price_from_yield(
        date(2025, 7, 2),
        flows,
        Decimal("0.075"),
        Frequency.ZERO,
        DayCountConvention.ACT_365F,
    )
    expected = Decimal("100") * (Decimal("1.075") ** (-Decimal("548") / Decimal("365")))
    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - expected) < Decimal("1e-8")

    solved_y = yield_to_maturity(
        date(2025, 7, 2),
        flows,
        res.clean_price,
        Frequency.ZERO,
        DayCountConvention.ACT_365F,
    )
    assert abs(solved_y - Decimal("0.075")) < Decimal("1e-9")


def test_solver_bisection_fallback_with_extreme_initial_guess() -> None:
    """Force Newton-Raphson out of domain on step 1 to exercise bisection fallback."""
    sched = generate_schedule(
        date(2025, 1, 15),
        date(2027, 1, 15),
        Frequency.SEMI_ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cashflows(sched, Decimal("0.08"), DayCountConvention.THIRTY_360_US)
    solved_y = yield_to_maturity(
        date(2025, 1, 15),
        flows,
        Decimal("103.7170984027"),
        Frequency.SEMI_ANNUAL,
        DayCountConvention.THIRTY_360_US,
        coupon_rate=Decimal("0.08"),
        initial_guess=Decimal("-1.95"),
    )
    assert abs(solved_y - Decimal("0.06")) < Decimal("1e-8")
