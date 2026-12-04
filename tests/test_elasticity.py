"""Phase 3 tests: log-log OLS price elasticity recovery, yield sensitivity, and degenerate guards."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.calendar import BusinessDayConvention
from bondengine.cashflows import generate_cashflows
from bondengine.daycount import DayCountConvention
from bondengine.elasticity import fit_price_elasticity, generate_synthetic_order_book
from bondengine.pricing import price_from_yield, with_elasticity
from bondengine.risk import analytical_risk
from bondengine.schedule import Frequency, StubType, generate_schedule


@pytest.mark.parametrize("true_b", [-2.4, -1.5, -0.6])
def test_recovers_known_elasticity_within_ci(true_b: float) -> None:
    prices = [92.0 + i * 0.8 for i in range(25)]
    obs = generate_synthetic_order_book(true_a=12.0, true_b=true_b, prices=prices, noise_std=0.015, seed=101)
    est = fit_price_elasticity(obs, confidence_level=0.95)
    assert est.ci_low <= true_b <= est.ci_high
    assert (est.ci_high - est.ci_low) < 0.5
    assert abs(est.elasticity_b - true_b) < 0.15
    assert est.r_squared > 0.80


def test_elasticity_bond_sensitivity_and_price_result_integration() -> None:
    sched = generate_schedule(
        date(2025, 1, 15),
        date(2030, 1, 15),
        Frequency.SEMI_ANNUAL,
        StubType.SHORT_FRONT,
        BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cashflows(sched, Decimal("0.08"), DayCountConvention.THIRTY_360_US)
    p_res = price_from_yield(
        date(2025, 1, 15),
        flows,
        Decimal("0.075"),
        Frequency.SEMI_ANNUAL,
        DayCountConvention.THIRTY_360_US,
        coupon_rate=Decimal("0.08"),
    )
    risk = analytical_risk(date(2025, 1, 15), flows, Decimal("0.075"), Frequency.SEMI_ANNUAL, DayCountConvention.THIRTY_360_US)

    prices = [95.0 + i * 0.5 for i in range(20)]
    obs_elastic = generate_synthetic_order_book(15.0, -1.8, prices, noise_std=0.02, seed=7)
    est = fit_price_elasticity(
        obs_elastic,
        modified_duration=risk.modified_duration,
        price_bounds=(95.0, 105.0),
    )
    enriched = with_elasticity(p_res, est)

    assert enriched.elasticity is not None
    # Negative elasticity + positive duration -> +1bp yield lowers price -> raises demand (> 0)
    assert enriched.elasticity.demand_pct_change_per_bp is not None
    assert enriched.elasticity.demand_pct_change_per_bp > 0.0
    # Elastic demand (b < -1) -> revenue-maximizing price is lower bound
    assert enriched.elasticity.suggested_price == 95.0

    # Inelastic demand (b > -1) -> revenue-maximizing price is upper bound
    obs_inelastic = generate_synthetic_order_book(10.0, -0.4, prices, noise_std=0.01, seed=8)
    est_inelastic = fit_price_elasticity(
        obs_inelastic,
        modified_duration=risk.modified_duration,
        price_bounds=(95.0, 105.0),
    )
    assert est_inelastic.suggested_price == 105.0


def test_degenerate_elasticity_inputs_rejected() -> None:
    # Tiny sample (< 3)
    with pytest.raises(ValueError, match="At least 3"):
        fit_price_elasticity([(100.0, 50.0), (101.0, 48.0)])

    # Zero price variance
    with pytest.raises(ValueError, match="Zero variance"):
        fit_price_elasticity([(100.0, 50.0), (100.0, 52.0), (100.0, 49.0)])

    # Non-positive price or quantity
    with pytest.raises(ValueError, match="strictly positive"):
        fit_price_elasticity([(100.0, 50.0), (-99.0, 52.0), (101.0, 49.0)])
