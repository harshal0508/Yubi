"""Smoke tests for CLI (`make run`) and optional UI payload handler (`make ui`)."""

from bondengine.__main__ import main as cli_main
from bondengine.ui import compute_ui_payload


def test_cli_end_to_end_runs_cleanly(capsys: object) -> None:
    cli_main()
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "YUBI BOND PRICING ENGINE" in captured.out
    assert "GOI-2030-GSEC" in captured.out
    assert "AAA-CORP-CALL-2029" in captured.out
    assert "Elasticity (Synthetic OLS" in captured.out
    assert "Completed end-to-end pipeline" in captured.out


def test_ui_payload_computation() -> None:
    out = compute_ui_payload(
        {
            "issue_date": "2025-01-15",
            "maturity_date": "2030-01-15",
            "settlement_date": "2025-08-18",
            "coupon_rate": "0.0750",
            "yield_rate": "0.0710",
            "frequency": "SEMI_ANNUAL",
            "day_count": "ACT/ACT (ISDA)",
            "amortization": "bullet",
        }
    )
    assert float(out["dirty_price"]) > 100.0
    assert float(out["clean_price"]) > 100.0
    assert float(out["accrued_interest"]) > 0.0
    assert float(out["dv01"]) > 0.0
    assert len(out["cashflows"]) == 10
