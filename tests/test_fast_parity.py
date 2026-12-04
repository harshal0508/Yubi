"""Phase 4 tests: numerical parity between vectorized NumPy fast path and Decimal golden engine."""

from datetime import date, timedelta
from decimal import Decimal
import random

import numpy as np
import pytest

from bondengine.calendar import BusinessDayConvention
from bondengine.cashflows import AmortizationType, generate_cashflows
from bondengine.daycount import DayCountConvention
from bondengine.fast import BatchBondInput, prepare_batch, price_batch_fast
from bondengine.pricing import price_from_yield
from bondengine.schedule import Frequency, StubType, generate_schedule


def test_fast_path_parity_with_decimal_on_randomized_bonds() -> None:
    rng = random.Random(998877)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY, Frequency.ZERO]
    dcs = list(DayCountConvention)

    items: list[BatchBondInput] = []
    yields_dec: list[Decimal] = []
    yields_flt: list[float] = []

    for _ in range(100):
        issue = date(2024, rng.randint(1, 12), rng.randint(1, 28))
        years = rng.randint(1, 8)
        maturity = date(issue.year + years, issue.month, issue.day)
        freq = rng.choice(freqs)
        dc = rng.choice(dcs)
        if freq == Frequency.ZERO:
            amort = AmortizationType.ZERO_COUPON
            coupon = Decimal("0")
        else:
            amort = rng.choice([AmortizationType.BULLET, AmortizationType.AMORTIZING_EQUAL])
            coupon = Decimal(str(round(rng.uniform(0.03, 0.12), 4)))

        yld = Decimal(str(round(rng.uniform(-0.01, 0.15), 4)))
        settle = issue + timedelta(days=rng.randint(0, 250))
        ex_days = rng.choice([0, 7])

        sched = generate_schedule(issue, maturity, freq, StubType.SHORT_FRONT, BusinessDayConvention.MODIFIED_FOLLOWING)
        flows = generate_cashflows(sched, coupon, dc, Decimal("100"), amort)
        items.append(
            BatchBondInput(
                settlement_date=settle,
                cashflows=flows,
                frequency=freq,
                day_count=dc,
                coupon_rate=coupon,
                ex_coupon_days=ex_days,
            )
        )
        yields_dec.append(yld)
        yields_flt.append(float(yld))

    batch = prepare_batch(items)
    fast_res = price_batch_fast(batch, np.asarray(yields_flt, dtype=np.float64))

    for i, (b, y) in enumerate(zip(items, yields_dec)):
        ref = price_from_yield(
            b.settlement_date,
            b.cashflows,
            y,
            b.frequency,
            b.day_count,
            coupon_rate=b.coupon_rate,
            ex_coupon_days=b.ex_coupon_days,
        )
        assert abs(float(ref.dirty_price) - fast_res.dirty_prices[i]) < 1e-10
        assert abs(float(ref.clean_price) - fast_res.clean_prices[i]) < 1e-10
        assert abs(float(ref.accrued_interest) - fast_res.accrued_interest[i]) < 1e-12


def test_empty_batch_and_invalid_yield_guarded() -> None:
    empty = prepare_batch([])
    res = price_batch_fast(empty, [])
    assert res.dirty_prices.size == 0
    assert res.clean_prices.size == 0

    sched = generate_schedule(date(2025, 1, 1), date(2026, 1, 1), Frequency.ANNUAL)
    flows = generate_cashflows(sched, Decimal("0.05"), DayCountConvention.ACT_365F)
    batch = prepare_batch([BatchBondInput(date(2025, 1, 1), flows, Frequency.ANNUAL, DayCountConvention.ACT_365F, Decimal("0.05"))])
    with pytest.raises(ValueError, match="1 \\+ y/m > 0"):
        price_batch_fast(batch, [-1.0])
