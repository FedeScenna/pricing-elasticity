"""Data-quality check: which SKUs have enough information to estimate an elasticity?

Run it on the raw panel before fitting. Unlike the models, it accepts zero or
missing quantities and prices, since those are part of what it measures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricing_elasticity._panel import _load_panel


@dataclass(frozen=True)
class DataQualityReport:
    """Output of :func:`data_quality`.

    Attributes
    ----------
    products
        One row per SKU, largest revenue first: ``sku, n_periods, n_prices,
        price_sd, promo_share, no_sales_share, revenue_share, score, estimable,
        issues``.
    score
        Revenue-weighted average of the SKU scores, 0-100.
    estimable_revenue_share
        Share of revenue from SKUs that pass every check.
    """

    products: pd.DataFrame
    score: float
    estimable_revenue_share: float


def data_quality(
    df: pd.DataFrame,
    *,
    sku_col: str = "sku",
    price_col: str = "price",
    quantity_col: str = "quantity",
    date_col: str = "date",
    promo_col: str | None = None,
    min_periods: int = 26,
    min_prices: int = 3,
    min_price_sd: float = 0.02,
    max_promo_share: float = 0.5,
    max_no_sales_share: float = 0.2,
) -> DataQualityReport:
    """Score each SKU's data from 0 to 100 on five checks.

    Each check contributes equally and earns partial credit when it fails, so a
    SKU scores 100 only if it passes all of them (``estimable``). The default
    thresholds are rules of thumb, not statistical guarantees.

    Parameters
    ----------
    df
        Panel with at most one row per SKU and period.
    promo_col
        Promotion flag, boolean or numeric (0 = no promotion). Without it, promotions are not checked and promotional
        discounts count as ordinary price variation.
    min_periods
        Minimum number of periods with sales.
    min_prices
        Minimum number of distinct regular (non-promotional) prices. Prices
        within about 1% of each other count as one.
    min_price_sd
        Minimum standard deviation of the log price, measured within regular
        and within promotional periods. This is the variation that remains to
        identify the elasticity once ``promo`` is used as a control.
    max_promo_share
        Maximum share of selling periods on promotion.
    max_no_sales_share
        Maximum share of periods without sales, from the SKU's first period to
        the last period in ``df``. Both zero-quantity rows and absent rows
        count, so this is a proxy for stock-outs and discontinued products.
    """
    if min_periods < 1 or min_prices < 2 or min_price_sd <= 0:
        raise ValueError("min_periods must be >= 1, min_prices >= 2 and min_price_sd > 0")
    if not (0 <= max_promo_share < 1 and 0 <= max_no_sales_share < 1):
        raise ValueError("max_promo_share and max_no_sales_share must be in [0, 1)")

    data = _load_panel(df, sku=sku_col, date=date_col, price=price_col, quantity=quantity_col, promo=promo_col)
    data = data.replace([np.inf, -np.inf], np.nan)
    data["promo"] = data["promo"].fillna(0) != 0

    rows = []
    for sku, group in data.groupby("sku", sort=True):
        expected = max(group["age"].max() + 1, len(group))
        sold = group[(group["quantity"] > 0) & (group["price"] > 0)]
        log_price = np.log(sold["price"])
        within = log_price - log_price.groupby(sold["promo"]).transform("mean")
        rows.append(
            {
                "sku": sku,
                "n_periods": len(sold),
                "n_prices": _count_prices(log_price[~sold["promo"]].to_numpy()),
                "price_sd": float(np.sqrt((within**2).mean())) if len(sold) else 0.0,
                "promo_share": float(sold["promo"].mean()) if len(sold) else 0.0,
                "no_sales_share": 1 - len(sold) / expected,
                "revenue": float((sold["price"] * sold["quantity"]).sum()),
            }
        )
    products = pd.DataFrame(rows)

    revenue = products.pop("revenue")
    if revenue.sum() <= 0:
        raise ValueError("df has no periods with positive price and quantity")
    products["revenue_share"] = revenue / revenue.sum()

    # Credit per check in [0, 1]; exactly 1 when the check passes.
    credit = pd.DataFrame(
        {
            "short history": products["n_periods"] / min_periods,
            "few price changes": (products["n_prices"] - 1) / (min_prices - 1),
            "little price variation": products["price_sd"] / min_price_sd,
            "mostly on promotion": (1 - products["promo_share"]) / (1 - max_promo_share),
            "periods without sales": (1 - products["no_sales_share"]) / (1 - max_no_sales_share),
        }
    ).clip(0, 1)
    failed = credit < 1 - 1e-9
    products["score"] = 100 * credit.mean(axis=1)
    products["estimable"] = ~failed.any(axis=1)
    products["issues"] = [", ".join(credit.columns[row]) for row in failed.to_numpy()]
    products = products.sort_values("revenue_share", ascending=False, kind="stable").reset_index(drop=True)

    return DataQualityReport(
        products=products,
        score=float((products["score"] * products["revenue_share"]).sum()),
        estimable_revenue_share=float(products.loc[products["estimable"], "revenue_share"].sum()),
    )


def _count_prices(log_prices: np.ndarray, tolerance: float = 0.01) -> int:
    """Number of price levels, starting a new one when more than ``tolerance`` above the current level's lowest."""
    count, level = 0, -np.inf
    for value in np.sort(log_prices):
        if value > level + tolerance:
            count, level = count + 1, value
    return count
