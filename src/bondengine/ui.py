"""Optional dependency-free single-page interactive web UI (`make ui`)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from typing import Any

from bondengine.calendar import IndianHolidayCalendar
from bondengine.cashflows import generate_cashflows
from bondengine.elasticity import fit_price_elasticity, generate_synthetic_order_book
from bondengine.models import BondTermSheet
from bondengine.pricing import price_from_yield
from bondengine.risk import analytical_risk
from bondengine.schedule import generate_schedule

_HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Yubi Bond Pricing Engine — Interactive Workbench</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 980px; color: #0f172a; background: #f8fafc; }
  h1 { font-size: 1.4rem; margin-bottom: 4px; }
  .sub { color: #475569; margin-bottom: 18px; font-size: 0.9rem; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; background: #fff; padding: 16px; border-radius: 10px; border: 1px solid #e2e8f0; }
  label { display: flex; flex-direction: column; font-size: 0.8rem; font-weight: 600; color: #334155; gap: 4px; }
  input, select { padding: 7px 8px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.9rem; }
  button { grid-column: span 4; padding: 10px; background: #0f172a; color: #fff; border: 0; border-radius: 6px; font-weight: 600; cursor: pointer; }
  button:hover { background: #1e293b; }
  .cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 16px; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; }
  .card .k { font-size: 0.75rem; color: #64748b; text-transform: uppercase; }
  .card .v { font-size: 1.25rem; font-weight: 700; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; margin-top: 16px; background: #fff; border: 1px solid #e2e8f0; font-size: 0.85rem; }
  th, td { padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  #err { color: #b91c1c; margin-top: 10px; font-weight: 600; }
</style>
</head>
<body>
  <h1>Yubi High-Precision Bond Pricing Engine</h1>
  <div class="sub">Golden Decimal Reference Engine + Analytical Risk + Log-Log OLS Elasticity</div>
  <form id="f" class="grid">
    <label>Issue Date<input name="issue_date" type="date" value="2025-01-15"></label>
    <label>Maturity Date<input name="maturity_date" type="date" value="2030-01-15"></label>
    <label>Settlement Date<input name="settlement_date" type="date" value="2025-08-18"></label>
    <label>Coupon Rate (dec)<input name="coupon_rate" type="number" step="0.0001" value="0.0750"></label>
    <label>Yield (dec)<input name="yield_rate" type="number" step="0.0001" value="0.0710"></label>
    <label>Frequency
      <select name="frequency">
        <option value="SEMI_ANNUAL" selected>Semi-Annual</option>
        <option value="ANNUAL">Annual</option>
        <option value="QUARTERLY">Quarterly</option>
        <option value="MONTHLY">Monthly</option>
        <option value="ZERO">Zero</option>
      </select>
    </label>
    <label>Day Count
      <select name="day_count">
        <option value="ACT/ACT (ISDA)" selected>ACT/ACT (ISDA)</option>
        <option value="30/360 US">30/360 US</option>
        <option value="30E/360">30E/360</option>
        <option value="ACT/360">ACT/360</option>
        <option value="ACT/365F">ACT/365F</option>
      </select>
    </label>
    <label>Amortization
      <select name="amortization">
        <option value="bullet" selected>Bullet</option>
        <option value="amortizing_equal">Amortizing Equal</option>
        <option value="zero_coupon">Zero Coupon</option>
      </select>
    </label>
    <button type="submit">Price Bond & Compute Risk</button>
  </form>
  <div id="err"></div>
  <div class="cards" id="cards"></div>
  <table id="flows"><thead><tr><th>Pay Date</th><th>Accrual Start</th><th>Accrual End</th><th>Coupon</th><th>Principal</th><th>Total</th><th>Remaining</th></tr></thead><tbody></tbody></table>
<script>
async function priceBond(ev) {
  if (ev) ev.preventDefault();
  document.getElementById('err').textContent = '';
  const data = Object.fromEntries(new FormData(document.getElementById('f')).entries());
  const res = await fetch('/api/price', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
  const out = await res.json();
  if (!res.ok) { document.getElementById('err').textContent = out.error || 'Error'; return; }
  const cards = [
    ['Dirty Price', out.dirty_price], ['Clean Price', out.clean_price],
    ['Accrued Interest', out.accrued_interest], ['Modified Duration', out.modified_duration],
    ['Macaulay Duration', out.macaulay_duration], ['Convexity', out.convexity],
    ['DV01 (per 100)', out.dv01], ['Elasticity b (95% CI)', out.elasticity_summary],
  ];
  document.getElementById('cards').innerHTML = cards.map(([k,v]) => `<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
  document.querySelector('#flows tbody').innerHTML = out.cashflows.map(c =>
    `<tr><td>${c.payment_date}</td><td>${c.accrual_start}</td><td>${c.accrual_end}</td><td>${c.coupon}</td><td>${c.principal}</td><td>${c.total}</td><td>${c.remaining}</td></tr>`
  ).join('');
}
document.getElementById('f').addEventListener('submit', priceBond);
priceBond();
</script>
</body>
</html>"""


def compute_ui_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate UI input via BondTermSheet and return formatted Decimal pricing & risk."""
    sheet = BondTermSheet(
        bond_id="UI-BOND",
        issue_date=date.fromisoformat(str(payload["issue_date"])),
        maturity_date=date.fromisoformat(str(payload["maturity_date"])),
        coupon_rate=Decimal(str(payload["coupon_rate"])),
        frequency=payload["frequency"],
        day_count=payload["day_count"],
        amortization=payload["amortization"],
    )
    settle = date.fromisoformat(str(payload["settlement_date"]))
    yld = Decimal(str(payload["yield_rate"]))

    sched = generate_schedule(
        sheet.issue_date,
        sheet.maturity_date,
        sheet.frequency,
        sheet.stub,
        sheet.business_day_convention,
        cal=IndianHolidayCalendar(),
    )
    flows = generate_cashflows(sched, sheet.coupon_rate, sheet.day_count, sheet.face_value, sheet.amortization)
    px = price_from_yield(settle, flows, yld, sheet.frequency, sheet.day_count, coupon_rate=sheet.coupon_rate)
    rsk = analytical_risk(settle, flows, yld, sheet.frequency, sheet.day_count)

    obs = generate_synthetic_order_book(15.0, -1.75, [94.0 + i * 0.6 for i in range(25)], noise_std=0.02, seed=42)
    el = fit_price_elasticity(obs, modified_duration=rsk.modified_duration)

    return {
        "dirty_price": f"{px.dirty_price:.6f}",
        "clean_price": f"{px.clean_price:.6f}",
        "accrued_interest": f"{px.accrued_interest:.6f}",
        "macaulay_duration": f"{rsk.macaulay_duration:.4f}",
        "modified_duration": f"{rsk.modified_duration:.4f}",
        "convexity": f"{rsk.convexity:.4f}",
        "dv01": f"{rsk.dv01:.6f}",
        "elasticity_summary": f"{el.elasticity_b:.2f} [{el.ci_low:.2f}, {el.ci_high:.2f}]",
        "cashflows": [
            {
                "payment_date": str(cf.payment_date),
                "accrual_start": str(cf.accrual_start),
                "accrual_end": str(cf.accrual_end),
                "coupon": f"{cf.coupon_amount:.4f}",
                "principal": f"{cf.principal_amount:.4f}",
                "total": f"{cf.total_amount:.4f}",
                "remaining": f"{cf.remaining_notional:.4f}",
            }
            for cf in flows
        ],
    }


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = _HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/api/price":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            out = compute_ui_payload(payload)
            status = 200
        except Exception as exc:
            out = {"error": str(exc)}
            status = 400
        body = json.dumps(out).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main(host: str = "127.0.0.1", port: int = 8050) -> None:
    """Launch the single-page web UI."""
    print(f"Serving bondengine UI at http://{host}:{port} (Ctrl+C to stop)")
    HTTPServer((host, port), _Handler).serve_forever()


if __name__ == "__main__":
    main()
