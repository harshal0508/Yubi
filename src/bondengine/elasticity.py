"""Log-log OLS price elasticity of demand and bond yield-sensitivity integration."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
import random
from typing import Sequence


@dataclass(frozen=True)
class ElasticityEstimate:
    """OLS log-log elasticity fit: ln Q = a + b ln P."""

    intercept_a: float
    elasticity_b: float
    std_error_b: float
    ci_low: float
    ci_high: float
    confidence_level: float
    r_squared: float
    n_obs: int
    demand_pct_change_per_bp: float | None = None
    suggested_price: float | None = None
    assumption_note: str = (
        "Estimated via OLS on synthetic order-book/subscription data: ln Q = a + b ln P."
    )


def _student_t_pdf(x: float, df: int) -> float:
    coeff = math.exp(math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0)) / math.sqrt(df * math.pi)
    return coeff * ((1.0 + (x * x) / df) ** (-(df + 1) / 2.0))


def _student_t_cdf_positive(t_val: float, df: int) -> float:
    """Numerical Simpson integration of Student-t PDF from 0 to t_val, returning P(T <= t_val)."""
    if t_val <= 0.0:
        return 0.5
    steps = max(400, int(math.ceil(t_val * 40.0)) * 2)
    h = t_val / steps
    acc = _student_t_pdf(0.0, df) + _student_t_pdf(t_val, df)
    for i in range(1, steps):
        w = 4.0 if i % 2 == 1 else 2.0
        acc += w * _student_t_pdf(i * h, df)
    return 0.5 + (h / 3.0) * acc


def _student_t_critical(confidence_level: float, df: int) -> float:
    """Two-sided Student-t critical value for given confidence level and degrees of freedom."""
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie in (0, 1)")
    target_cdf = 0.5 + confidence_level / 2.0
    lo, hi = 0.0, 2.0
    while _student_t_cdf_positive(hi, df) < target_cdf and hi < 1024.0:
        lo = hi
        hi *= 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf_positive(mid, df) < target_cdf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_synthetic_order_book(
    true_a: float,
    true_b: float,
    prices: Sequence[float],
    noise_std: float = 0.05,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """Generate synthetic (price, demand) pairs from ln Q = true_a + true_b * ln P + eps."""
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")
    rng = random.Random(seed)
    observations: list[tuple[float, float]] = []
    for p in prices:
        if p <= 0.0:
            raise ValueError("All prices must be positive")
        eps = rng.gauss(0.0, noise_std) if noise_std > 0.0 else 0.0
        q = math.exp(true_a + true_b * math.log(p) + eps)
        observations.append((p, q))
    return observations


def fit_price_elasticity(
    observations: Sequence[tuple[float, float]],
    confidence_level: float = 0.95,
    modified_duration: Decimal | float | None = None,
    price_bounds: tuple[float, float] = (90.0, 110.0),
) -> ElasticityEstimate:
    """Fit `ln Q = a + b ln P` by OLS and compute Student-t confidence interval for `b`.

    If `modified_duration` is provided, also computes:
        - `demand_pct_change_per_bp`: b * (-D_mod * 0.0001) * 100 (in %)
        - `suggested_price`: revenue-maximizing price R(P) = P * Q(P) within `price_bounds`.
    """
    n = len(observations)
    if n < 3:
        raise ValueError("At least 3 observations are required to fit elasticity with a confidence interval")

    xs: list[float] = []
    ys: list[float] = []
    for p, q in observations:
        if p <= 0.0 or q <= 0.0:
            raise ValueError("All price and quantity observations must be strictly positive")
        xs.append(math.log(p))
        ys.append(math.log(q))

    x_mean = sum(xs) / n
    y_mean = sum(ys) / n

    s_xx = sum((x - x_mean) ** 2 for x in xs)
    if s_xx <= 1e-15:
        raise ValueError("Zero variance in log(price); elasticity slope b is unidentifiable")

    s_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    b = s_xy / s_xx
    a = y_mean - b * x_mean

    sse = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    sst = sum((y - y_mean) ** 2 for y in ys)
    r_squared = 1.0 - (sse / sst) if sst > 1e-15 else 1.0

    df = n - 2
    se_b = math.sqrt((sse / df) / s_xx)
    t_crit = _student_t_critical(confidence_level, df)
    ci_low = b - t_crit * se_b
    ci_high = b + t_crit * se_b

    demand_pct_per_bp: float | None = None
    suggested_price: float | None = None
    if modified_duration is not None:
        d_mod = float(modified_duration)
        # dP/P for +1bp yield = -D_mod * 0.0001; dQ/Q = b * dP/P
        demand_pct_per_bp = b * (-d_mod * 0.0001) * 100.0
        p_min, p_max = price_bounds
        if p_min <= 0.0 or p_max < p_min:
            raise ValueError("Invalid price_bounds")
        # R(P) = exp(a) * P^(1 + b): increasing if b > -1, decreasing if b < -1
        if b > -1.0:
            suggested_price = p_max
        elif b < -1.0:
            suggested_price = p_min
        else:
            suggested_price = 0.5 * (p_min + p_max)

    return ElasticityEstimate(
        intercept_a=a,
        elasticity_b=b,
        std_error_b=se_b,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        r_squared=r_squared,
        n_obs=n,
        demand_pct_change_per_bp=demand_pct_per_bp,
        suggested_price=suggested_price,
    )
