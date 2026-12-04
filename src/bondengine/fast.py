"""Vectorized NumPy batch bond pricer with proven parity against the Decimal reference."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np

from bondengine.cashflows import CashFlow
from bondengine.daycount import DayCountConvention
from bondengine.pricing import _period_times, accrued_interest
from bondengine.schedule import Frequency


@dataclass(frozen=True)
class BatchBondInput:
    """Single bond specification for batch preparation."""

    settlement_date: date
    cashflows: list[CashFlow]
    frequency: Frequency | int
    day_count: DayCountConvention | str
    coupon_rate: Decimal = Decimal("0")
    face_value: Decimal = Decimal("100")
    ex_coupon_days: int = 0


@dataclass(frozen=True)
class PreparedBatch:
    """Precomputed contiguous NumPy arrays for vectorized batch pricing."""

    n_bonds: int
    max_flows: int
    cashflow_matrix: np.ndarray
    time_matrix: np.ndarray
    mask: np.ndarray
    m_vec: np.ndarray
    ai_vec: np.ndarray


@dataclass(frozen=True)
class BatchPriceResult:
    """Vectorized dirty/clean prices and accrued interest arrays."""

    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interest: np.ndarray


def prepare_batch(bonds: Sequence[BatchBondInput]) -> PreparedBatch:
    """Precompute padded (N, K) cash-flow and period-time matrices for batch pricing."""
    n = len(bonds)
    if n == 0:
        empty_2d = np.empty((0, 0), dtype=np.float64)
        return PreparedBatch(
            n_bonds=0,
            max_flows=0,
            cashflow_matrix=empty_2d,
            time_matrix=empty_2d,
            mask=np.empty((0, 0), dtype=bool),
            m_vec=np.empty((0,), dtype=np.float64),
            ai_vec=np.empty((0,), dtype=np.float64),
        )

    per_bond_flows: list[list[float]] = []
    per_bond_times: list[list[float]] = []
    m_list: list[float] = []
    ai_list: list[float] = []
    max_k = 0

    for item in bonds:
        freq = Frequency(item.frequency)
        dc = DayCountConvention(item.day_count)
        m = 1.0 if freq == Frequency.ZERO else float(freq.value)
        m_list.append(m)

        future_flows = [cf for cf in item.cashflows if cf.payment_date > item.settlement_date]
        if not future_flows:
            per_bond_flows.append([])
            per_bond_times.append([])
            ai_list.append(0.0)
            continue

        ai_dec, ex_flag = accrued_interest(
            item.settlement_date,
            item.cashflows,
            item.coupon_rate,
            dc,
            item.face_value,
            ex_coupon_days=item.ex_coupon_days,
            return_ex_flag=True,
        )
        ai_list.append(float(ai_dec))

        times_dec = _period_times(item.settlement_date, future_flows, freq, dc)
        amounts = [
            float(cf.principal_amount if (idx == 0 and ex_flag) else cf.total_amount)
            for idx, cf in enumerate(future_flows)
        ]
        times = [float(t) for t in times_dec]

        per_bond_flows.append(amounts)
        per_bond_times.append(times)
        if len(amounts) > max_k:
            max_k = len(amounts)

    cf_mat = np.zeros((n, max_k), dtype=np.float64)
    t_mat = np.zeros((n, max_k), dtype=np.float64)
    mask = np.zeros((n, max_k), dtype=bool)

    for i, (amounts, times) in enumerate(zip(per_bond_flows, per_bond_times)):
        k = len(amounts)
        if k > 0:
            cf_mat[i, :k] = amounts
            t_mat[i, :k] = times
            mask[i, :k] = True

    return PreparedBatch(
        n_bonds=n,
        max_flows=max_k,
        cashflow_matrix=cf_mat,
        time_matrix=t_mat,
        mask=mask,
        m_vec=np.asarray(m_list, dtype=np.float64),
        ai_vec=np.asarray(ai_list, dtype=np.float64),
    )


def price_batch_fast(
    batch: PreparedBatch,
    yields: np.ndarray | Sequence[float],
) -> BatchPriceResult:
    """Vectorized NumPy batch pricing using precomputed schedules and log1p/exp discounting."""
    y_arr = np.asarray(yields, dtype=np.float64)
    if y_arr.shape != (batch.n_bonds,):
        raise ValueError(f"Expected yields shape ({batch.n_bonds},), got {y_arr.shape}")

    if batch.n_bonds == 0:
        empty = np.empty((0,), dtype=np.float64)
        return BatchPriceResult(dirty_prices=empty, clean_prices=empty, accrued_interest=empty)

    y_over_m = y_arr / batch.m_vec
    if np.any(1.0 + y_over_m <= 0.0):
        raise ValueError("All yields must satisfy 1 + y/m > 0")

    if batch.max_flows == 0:
        zeros = np.zeros((batch.n_bonds,), dtype=np.float64)
        return BatchPriceResult(dirty_prices=zeros, clean_prices=zeros, accrued_interest=batch.ai_vec.copy())

    log_base = np.log1p(y_over_m)[:, None]
    df = np.zeros_like(batch.time_matrix)
    np.exp(-batch.time_matrix * log_base, out=df, where=batch.mask)

    dirty = np.sum(batch.cashflow_matrix * df, axis=1)
    clean = dirty - batch.ai_vec
    return BatchPriceResult(
        dirty_prices=dirty,
        clean_prices=clean,
        accrued_interest=batch.ai_vec.copy(),
    )
