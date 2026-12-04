"""Pydantic term-sheet schemas and JSON/CSV parsers with strict validation."""

from __future__ import annotations

import csv
import io
import json
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bondengine.calendar import BusinessDayConvention
from bondengine.cashflows import AmortizationType
from bondengine.daycount import DayCountConvention
from bondengine.schedule import Frequency, StubType


class CallPutOption(BaseModel):
    """Embedded call or put schedule entry."""

    model_config = ConfigDict(extra="forbid")

    option_date: date
    option_type: Literal["call", "put"]
    strike_price: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))


class BondTermSheet(BaseModel):
    """Validated bond term sheet supporting JSON and CSV ingestion."""

    model_config = ConfigDict(extra="forbid")

    bond_id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ISDA
    face_value: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    amortization: AmortizationType = AmortizationType.BULLET
    stub: StubType = StubType.SHORT_FRONT
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    settlement_lag_days: int = Field(default=1, ge=0, le=5)
    ex_coupon_days: int = Field(default=0, ge=0, le=60)
    record_date_days: int | None = Field(default=None, ge=0, le=60)
    options: list[CallPutOption] = Field(default_factory=list)

    @field_validator("frequency", mode="before")
    @classmethod
    def _parse_frequency(cls, value: object) -> Frequency:
        if isinstance(value, Frequency):
            return value
        if isinstance(value, str):
            normalized = value.strip().upper()
            mapping = {
                "ZERO": Frequency.ZERO,
                "ANNUAL": Frequency.ANNUAL,
                "SEMI_ANNUAL": Frequency.SEMI_ANNUAL,
                "SEMI-ANNUAL": Frequency.SEMI_ANNUAL,
                "QUARTERLY": Frequency.QUARTERLY,
                "MONTHLY": Frequency.MONTHLY,
            }
            if normalized in mapping:
                return mapping[normalized]
            if normalized.isdigit():
                return Frequency(int(normalized))
        if isinstance(value, int):
            return Frequency(value)
        raise ValueError(f"Unsupported frequency: {value!r}")

    @model_validator(mode="after")
    def _validate_dates_and_options(self) -> BondTermSheet:
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after issue_date ({self.issue_date})"
            )
        if self.amortization == AmortizationType.ZERO_COUPON and self.coupon_rate != Decimal("0"):
            raise ValueError("zero_coupon bond must have coupon_rate == 0")
        for opt in self.options:
            if not (self.issue_date < opt.option_date < self.maturity_date):
                raise ValueError(
                    f"option_date ({opt.option_date}) must lie strictly between "
                    f"issue_date ({self.issue_date}) and maturity_date ({self.maturity_date})"
                )
        return self


def parse_term_sheet_json(raw_json: str) -> BondTermSheet:
    """Parse and validate a single BondTermSheet from a JSON string."""
    return BondTermSheet.model_validate_json(raw_json)


def parse_term_sheets_csv(raw_csv: str) -> list[BondTermSheet]:
    """Parse and validate a list of BondTermSheets from CSV text.

    Required CSV columns:
        bond_id, issue_date, maturity_date, coupon_rate
    Optional columns:
        frequency, day_count, face_value, amortization, stub,
        business_day_convention, settlement_lag_days, ex_coupon_days,
        record_date_days, options (JSON array)
    """
    reader = csv.DictReader(io.StringIO(raw_csv.strip()))
    if reader.fieldnames is None:
        raise ValueError("CSV input is empty or missing header row")

    required = {"bond_id", "issue_date", "maturity_date", "coupon_rate"}
    missing = required - set(reader.fieldnames)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    sheets: list[BondTermSheet] = []
    for row_idx, row in enumerate(reader, start=2):
        cleaned: dict[str, object] = {k: v.strip() for k, v in row.items() if v is not None and v.strip() != ""}
        if "options" in cleaned:
            try:
                cleaned["options"] = json.loads(str(cleaned["options"]))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Row {row_idx}: invalid JSON in 'options' column: {exc}") from exc
        try:
            sheets.append(BondTermSheet.model_validate(cleaned))
        except Exception as exc:
            raise ValueError(f"Row {row_idx}: {exc}") from exc
    return sheets
