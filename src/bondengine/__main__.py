"""End-to-end CLI entry point for `make run` and `docker run`."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import time

from bondengine import __version__
from bondengine.bench import run_benchmark
from bondengine.calendar import IndianHolidayCalendar
from bondengine.cashflows import generate_cashflows
from bondengine.curve import YieldCurve, price_on_curve
from bondengine.elasticity import fit_price_elasticity, generate_synthetic_order_book
from bondengine.models import parse_term_sheet_json
from bondengine.pricing import price_from_yield, resolve_settlement_date, with_elasticity
from bondengine.risk import analytical_risk, bump_and_reprice_risk
from bondengine.schedule import generate_schedule
from bondengine.solver import yield_to_maturity, yield_to_worst


_SAMPLE_TERM_SHEETS_JSON: tuple[tuple[str, Decimal], ...] = (
    (
        """{
            "bond_id": "GOI-2030-GSEC",
            "issue_date": "2025-01-15",
            "maturity_date": "2030-01-15",
            "coupon_rate": "0.0718",
            "frequency": "SEMI_ANNUAL",
            "day_count": "ACT/ACT (ISDA)",
            "amortization": "bullet",
            "settlement_lag_days": 1
        }""",
        Decimal("0.0000"),
    ),
    (
        """{
            "bond_id": "AAA-CORP-CALL-2029",
            "issue_date": "2025-02-01",
            "maturity_date": "2029-02-01",
            "coupon_rate": "0.0860",
            "frequency": "SEMI_ANNUAL",
            "day_count": "ACT/365F",
            "amortization": "bullet",
            "settlement_lag_days": 2,
            "ex_coupon_days": 7,
            "options": [
                {"option_date": "2027-02-01", "option_type": "call", "strike_price": "100.50"}
            ]
        }""",
        Decimal("0.0110"),
    ),
    (
        """{
            "bond_id": "INFRA-AMORT-2028",
            "issue_date": "2025-01-15",
            "maturity_date": "2028-01-15",
            "coupon_rate": "0.0825",
            "frequency": "QUARTERLY",
            "day_count": "30/360 US",
            "amortization": "amortizing_equal",
            "settlement_lag_days": 2
        }""",
        Decimal("0.0145"),
    ),
    (
        """{
            "bond_id": "ZERO-SLB-2027",
            "issue_date": "2025-01-01",
            "maturity_date": "2027-07-01",
            "coupon_rate": "0",
            "frequency": "ZERO",
            "day_count": "ACT/365F",
            "amortization": "zero_coupon",
            "settlement_lag_days": 1
        }""",
        Decimal("0.0085"),
    ),
)


def main() -> None:
    """Execute end-to-end sample valuation, risk, elasticity, and benchmark report."""
    t_start = time.perf_counter()
    trade_date = date(2025, 8, 14)  # Exercises T+1/T+2 across Indian Independence Day (Aug 15) + weekend
    cal = IndianHolidayCalendar()

    gsec_curve = YieldCurve(
        [
            (Decimal("0.5"), Decimal("0.0645")),
            (Decimal("1.0"), Decimal("0.0668")),
            (Decimal("2.0"), Decimal("0.0685")),
            (Decimal("3.0"), Decimal("0.0698")),
            (Decimal("5.0"), Decimal("0.0712")),
            (Decimal("10.0"), Decimal("0.0725")),
        ],
        interpolation="log_linear",
    )

    print("=" * 92)
    print(f"YUBI BOND PRICING ENGINE v{__version__} | Trade Date: {trade_date} (Indian Holiday Calendar)")
    print("=" * 92)
    print(
        f"{'Bond ID':<20} {'Settle':<11} {'Dirty':>9} {'Accrued':>8} {'Clean':>9} "
        f"{'YTM%':>7} {'YTW%':>7} {'D_mod':>6} {'Convx':>7} {'DV01':>7}"
    )
    print("-" * 92)

    first_bond_summary = None

    for raw_json, spread in _SAMPLE_TERM_SHEETS_JSON:
        sheet = parse_term_sheet_json(raw_json)
        settle = resolve_settlement_date(trade_date, sheet.settlement_lag_days, cal)
        sched = generate_schedule(
            sheet.issue_date,
            sheet.maturity_date,
            sheet.frequency,
            sheet.stub,
            sheet.business_day_convention,
            cal=cal,
        )
        flows = generate_cashflows(
            sched,
            sheet.coupon_rate,
            sheet.day_count,
            sheet.face_value,
            sheet.amortization,
        )
        curve_px = price_on_curve(
            settle,
            flows,
            gsec_curve,
            sheet.day_count,
            credit_spread=spread,
            coupon_rate=sheet.coupon_rate,
            face_value=sheet.face_value,
            ex_coupon_days=sheet.ex_coupon_days,
        )
        ytm = yield_to_maturity(
            settle,
            flows,
            curve_px.clean_price,
            sheet.frequency,
            sheet.day_count,
            coupon_rate=sheet.coupon_rate,
            face_value=sheet.face_value,
            ex_coupon_days=sheet.ex_coupon_days,
        )
        ytw_res = yield_to_worst(
            settle,
            flows,
            curve_px.clean_price,
            sheet.frequency,
            sheet.day_count,
            sheet.options,
            coupon_rate=sheet.coupon_rate,
            face_value=sheet.face_value,
            ex_coupon_days=sheet.ex_coupon_days,
        )
        ana_risk = analytical_risk(
            settle,
            flows,
            ytm,
            sheet.frequency,
            sheet.day_count,
            ex_coupon_days=sheet.ex_coupon_days,
        )
        bump_risk = bump_and_reprice_risk(
            settle,
            flows,
            ytm,
            sheet.frequency,
            sheet.day_count,
            coupon_rate=sheet.coupon_rate,
            face_value=sheet.face_value,
            ex_coupon_days=sheet.ex_coupon_days,
        )

        # Synthetic order-book elasticity demonstration on GOI benchmark
        if first_bond_summary is None:
            px_grid = [94.0 + i * 0.6 for i in range(25)]
            obs = generate_synthetic_order_book(true_a=15.0, true_b=-1.75, prices=px_grid, noise_std=0.02, seed=42)
            elast = fit_price_elasticity(
                obs,
                confidence_level=0.95,
                modified_duration=ana_risk.modified_duration,
                price_bounds=(95.0, 105.0),
            )
            enriched = with_elasticity(
                price_from_yield(
                    settle,
                    flows,
                    ytm,
                    sheet.frequency,
                    sheet.day_count,
                    coupon_rate=sheet.coupon_rate,
                    face_value=sheet.face_value,
                ),
                elast,
            )
            first_bond_summary = (sheet.bond_id, enriched, ana_risk, bump_risk)

        print(
            f"{sheet.bond_id:<20} {str(settle):<11} "
            f"{curve_px.dirty_price:>9.4f} {curve_px.accrued_interest:>8.4f} {curve_px.clean_price:>9.4f} "
            f"{ytm * 100:>6.3f}% {ytw_res.yield_to_worst * 100:>6.3f}% "
            f"{ana_risk.modified_duration:>6.3f} {ana_risk.convexity:>7.2f} {ana_risk.dv01:>7.4f}"
        )

    print("-" * 92)
    if first_bond_summary is not None:
        bid, enriched, ana_r, bump_r = first_bond_summary
        el = enriched.elasticity
        assert el is not None
        print(f"Risk Cross-Check ({bid}): Analytical DV01={ana_r.dv01:.6f} vs Bump-Reprice DV01={bump_r.dv01:.6f}")
        print(
            f"Elasticity (Synthetic OLS, ln Q = a + b ln P): b={el.elasticity_b:.4f} "
            f"(95% CI [{el.ci_low:.4f}, {el.ci_high:.4f}], R^2={el.r_squared:.4f})"
        )
        print(
            f"  -> Demand change per +1bp yield: {el.demand_pct_change_per_bp:+.4f}% | "
            f"Revenue-maximizing price in [95, 105]: {el.suggested_price:.2f}"
        )

    print("-" * 92)
    rep = run_benchmark(n_bonds=2000, write_markdown=False)
    print(
        f"Benchmark (N={rep.n_bonds:,}): Decimal p50={rep.single_p50_us:.1f}us p95={rep.single_p95_us:.1f}us "
        f"p99={rep.single_p99_us:.1f}us | Fast NumPy={rep.fast_throughput_bps:,.0f} bonds/s "
        f"({rep.speedup:.1f}x speedup) | Max parity diff={rep.max_abs_diff:.2e}"
    )
    elapsed = time.perf_counter() - t_start
    print(f"Completed end-to-end pipeline in {elapsed:.2f}s.")
    print("=" * 92)


if __name__ == "__main__":
    main()
