"""Phase 2 tests: Pydantic term sheets, yield curve, YTW, ex-coupon, T+N, and risk parity."""

from datetime import date, timedelta
from decimal import Decimal
import random

import pytest
from pydantic import ValidationError

from bondengine.calendar import BusinessDayConvention
from bondengine.cashflows import AmortizationType, generate_cashflows
from bondengine.curve import YieldCurve, price_on_curve
from bondengine.daycount import DayCountConvention
from bondengine.models import CallPutOption, parse_term_sheet_json, parse_term_sheets_csv
from bondengine.pricing import accrued_interest, price_from_yield, resolve_settlement_date
from bondengine.risk import analytical_risk, bump_and_reprice_risk
from bondengine.schedule import Frequency, StubType, generate_schedule
from bondengine.solver import yield_to_worst


def test_term_sheet_json_and_csv_parsing() -> None:
    raw_json = """
    {
        "bond_id": "IN-CORP-2030",
        "issue_date": "2025-01-15",
        "maturity_date": "2030-01-15",
        "coupon_rate": "0.0825",
        "frequency": "SEMI_ANNUAL",
        "day_count": "ACT/365F",
        "settlement_lag_days": 2,
        "ex_coupon_days": 7,
        "options": [
            {"option_date": "2028-01-15", "option_type": "call", "strike_price": "101.5"}
        ]
    }
    """
    sheet = parse_term_sheet_json(raw_json)
    assert sheet.bond_id == "IN-CORP-2030"
    assert sheet.frequency == Frequency.SEMI_ANNUAL
    assert sheet.settlement_lag_days == 2
    assert len(sheet.options) == 1

    raw_csv = (
        "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count,settlement_lag_days\n"
        "BOND-A,2025-01-15,2028-01-15,0.075,ANNUAL,30/360 US,1\n"
        "BOND-B,2025-02-01,2029-02-01,0.080,QUARTERLY,ACT/365F,2\n"
    )
    sheets = parse_term_sheets_csv(raw_csv)
    assert len(sheets) == 2
    assert sheets[0].frequency == Frequency.ANNUAL
    assert sheets[1].day_count == DayCountConvention.ACT_365F


def test_malformed_term_sheets_rejected_with_readable_errors() -> None:
    # maturity <= issue
    with pytest.raises(ValidationError, match="maturity_date"):
        parse_term_sheet_json(
            '{"bond_id":"BAD1","issue_date":"2026-01-01","maturity_date":"2025-01-01","coupon_rate":"0.05"}'
        )

    # option_date outside issue..maturity
    with pytest.raises(ValidationError, match="option_date"):
        parse_term_sheet_json(
            '{"bond_id":"BAD2","issue_date":"2025-01-01","maturity_date":"2027-01-01",'
            '"coupon_rate":"0.05","options":[{"option_date":"2028-01-01","option_type":"call","strike_price":"100"}]}'
        )

    # missing CSV column
    with pytest.raises(ValueError, match="missing required columns"):
        parse_term_sheets_csv("bond_id,issue_date\nX,2025-01-01\n")


def test_settlement_lag_and_ex_coupon_behavior() -> None:
    # Trade on Thursday 2025-08-14 with T+1: 2025-08-15 is Independence Day, 16-17 weekend -> Mon 2025-08-18
    settle = resolve_settlement_date(date(2025, 8, 14), settlement_lag_days=1)
    assert settle == date(2025, 8, 18)

    sched = generate_schedule(
        date(2025, 1, 15),
        date(2027, 1, 15),
        Frequency.SEMI_ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cashflows(sched, Decimal("0.08"), DayCountConvention.THIRTY_360_US)
    # Within 7 days before 2025-07-15 -> ex-coupon -> negative accrued interest
    ai_ex = accrued_interest(date(2025, 7, 10), flows, Decimal("0.08"), DayCountConvention.THIRTY_360_US, ex_coupon_days=7)
    assert ai_ex < Decimal("0")

    p_ex = price_from_yield(
        date(2025, 7, 10),
        flows,
        Decimal("0.08"),
        Frequency.SEMI_ANNUAL,
        DayCountConvention.THIRTY_360_US,
        coupon_rate=Decimal("0.08"),
        ex_coupon_days=7,
    )
    assert p_ex.accrued_interest == ai_ex
    assert p_ex.clean_price == p_ex.dirty_price - ai_ex


def test_yield_curve_linear_and_log_linear_pricing() -> None:
    gsec = [
        (Decimal("0.5"), Decimal("0.065")),
        (Decimal("1.0"), Decimal("0.068")),
        (Decimal("2.0"), Decimal("0.070")),
        (Decimal("5.0"), Decimal("0.073")),
    ]
    lin_curve = YieldCurve(gsec, interpolation="linear")
    log_curve = YieldCurve(gsec, interpolation="log_linear")

    assert lin_curve.zero_rate(Decimal("1.5")) == Decimal("0.069")
    assert log_curve.discount_factor(Decimal("2.0")) == (Decimal("-0.070") * Decimal("2.0")).exp()

    sched = generate_schedule(
        date(2025, 1, 15),
        date(2028, 1, 15),
        Frequency.SEMI_ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cashflows(sched, Decimal("0.08"), DayCountConvention.ACT_365F)
    p_gsec = price_on_curve(date(2025, 1, 15), flows, lin_curve, DayCountConvention.ACT_365F, Decimal("0"), Decimal("0.08"))
    p_corp = price_on_curve(date(2025, 1, 15), flows, lin_curve, DayCountConvention.ACT_365F, Decimal("0.015"), Decimal("0.08"))
    assert p_corp.dirty_price < p_gsec.dirty_price


def test_call_put_yield_to_worst() -> None:
    sched = generate_schedule(
        date(2025, 1, 15),
        date(2030, 1, 15),
        Frequency.SEMI_ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cashflows(sched, Decimal("0.09"), DayCountConvention.THIRTY_360_US)
    options = [
        CallPutOption(option_date=date(2027, 1, 15), option_type="call", strike_price=Decimal("100")),
        CallPutOption(option_date=date(2028, 1, 15), option_type="put", strike_price=Decimal("100")),
    ]
    # Premium price 106 -> callable at 100 in 2Y yields much less than YTM
    ytw_res = yield_to_worst(
        date(2025, 1, 15),
        flows,
        Decimal("106"),
        Frequency.SEMI_ANNUAL,
        DayCountConvention.THIRTY_360_US,
        options,
        coupon_rate=Decimal("0.09"),
    )
    assert ytw_res.worst_type == "call"
    assert ytw_res.worst_date == date(2027, 1, 15)
    assert ytw_res.yield_to_worst < ytw_res.yield_to_maturity
    assert len(ytw_res.option_yields) == 2


def test_analytical_vs_bump_and_reprice_risk_random_bonds() -> None:
    """Cross-check analytical vs central-difference bump-and-reprice on 12 random bonds."""
    rng = random.Random(20261204)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    dcs = [
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
    ]
    amorts = [AmortizationType.BULLET, AmortizationType.AMORTIZING_EQUAL]

    for _ in range(12):
        issue = date(2024, rng.randint(1, 12), rng.randint(1, 28))
        years = rng.randint(2, 10)
        maturity = date(issue.year + years, issue.month, issue.day)
        freq = rng.choice(freqs)
        dc = rng.choice(dcs)
        amort = rng.choice(amorts)
        coupon = Decimal(str(round(rng.uniform(0.04, 0.12), 4)))
        yld = Decimal(str(round(rng.uniform(0.03, 0.14), 4)))
        settle = issue + timedelta(days=rng.randint(0, 300))

        sched = generate_schedule(issue, maturity, freq, StubType.SHORT_FRONT, BusinessDayConvention.UNADJUSTED)
        flows = generate_cashflows(sched, coupon, dc, Decimal("100"), amort)

        ana = analytical_risk(settle, flows, yld, freq, dc)
        num = bump_and_reprice_risk(settle, flows, yld, freq, dc, coupon_rate=coupon)

        assert abs(ana.macaulay_duration - num.macaulay_duration) / ana.macaulay_duration < Decimal("1e-5")
        assert abs(ana.modified_duration - num.modified_duration) / ana.modified_duration < Decimal("1e-5")
        assert abs(ana.convexity - num.convexity) / ana.convexity < Decimal("1e-4")
        assert abs(ana.dv01 - num.dv01) / ana.dv01 < Decimal("1e-5")
