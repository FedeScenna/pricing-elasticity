"""Price recommendations from a fitted log-log model.

For each SKU a grid of price changes is evaluated on every posterior draw of the
own-price elasticity, holding competitor prices and all other drivers constant::

    units(change)  = base_units * (1 + change) ** elasticity
    profit(change) = (base_price * (1 + change) - unit_cost) * units(change)

A change is only recommended when it is probable enough to beat the current price.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from pricing_elasticity._panel import _load_panel
from pricing_elasticity.models._summary import _hdi
from pricing_elasticity.models.loglog import LogLogDemandModel

DEFAULT_CHANGES = (-0.15, -0.10, -0.05, 0.05, 0.10, 0.15)


def recommend(
    model: LogLogDemandModel,
    df: pd.DataFrame,
    unit_costs: Mapping[str, float] | pd.Series | None = None,
    *,
    objective: str = "profit",
    changes: Sequence[float] = DEFAULT_CHANGES,
    min_confidence: float = 0.8,
    baseline_periods: int = 8,
    promo_col: str | None = None,
    hdi_prob: float = 0.94,
) -> pd.DataFrame:
    """Recommend a price change (or none) for every SKU in ``df``.

    Among the ``changes`` whose posterior probability of improving the objective
    is at least ``min_confidence``, the one with the largest expected gain is
    chosen. If there is none, the action is ``"hold"``.

    Parameters
    ----------
    model
        A fitted :class:`LogLogDemandModel`.
    df
        Sales panel with the model's SKU, price, quantity and date columns, and
        at most one row per SKU and period. It sets the current price and
        volume, and may cover a subset of the SKUs. Its last date is taken as
        today, and periods without a row count as zero sales.
    unit_costs
        Unit cost per SKU, in the same currency as the price. Required when
        ``objective="profit"`` and ignored when ``objective="revenue"``.
    objective
        ``"profit"`` or ``"revenue"``.
    changes
        Relative price changes to evaluate (``0.05`` = +5%). They are also the
        guardrail: nothing beyond them is ever recommended.
    min_confidence
        Minimum probability that the change improves the objective.
    baseline_periods
        Number of most recent periods used for the current units. The current
        price is the latest one, and units sold at earlier prices are converted
        to it with the elasticity. A SKU without sales in these periods is held.
    promo_col
        Promotion flag, boolean or numeric (0 = no promotion). Promotional
        periods are left out of the baseline.
    hdi_prob
        Probability mass of the interval for the gain.

    Returns
    -------
    pd.DataFrame
        One row per SKU. Monetary amounts are per period of ``df``:

        - ``sku, action ('raise'|'lower'|'hold'), change, price, new_price``
        - ``units, new_units``: current and expected units
        - ``base_value``: current profit or revenue
        - ``gain, gain_low, gain_high``: expected gain and its HDI
        - ``confidence``: P(gain > 0), NaN when holding
        - ``extrapolates``: the new price is outside the SKU's observed range
    """
    if not isinstance(model, LogLogDemandModel):
        raise TypeError(f"recommend() supports LogLogDemandModel only, got {type(model).__name__}")
    draws = model._own_elasticity_draws()
    if objective not in ("profit", "revenue"):
        raise ValueError(f"objective must be 'profit' or 'revenue', got {objective!r}")
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0, 1]")
    if baseline_periods < 1:
        raise ValueError("baseline_periods must be >= 1")
    grid = np.unique(np.asarray(changes, dtype=float))
    grid = grid[grid != 0]
    if grid.size == 0 or not np.isfinite(grid).all() or grid.min() <= -1:
        raise ValueError("changes needs at least one non-zero finite value, all greater than -1")

    panel = _prepare_panel(model, df, promo_col)
    skus = pd.Index(panel["sku"].unique())
    unknown = skus.difference(draws.columns).tolist()
    if unknown:
        raise ValueError(f"SKUs not in the fitted model: {unknown}")

    if objective == "profit":
        if unit_costs is None:
            raise ValueError("unit_costs is required when objective='profit'")
        cost = pd.Series(unit_costs, dtype=float).reindex(skus)
        bad = cost.index[~(np.isfinite(cost) & (cost >= 0))].tolist()
        if bad:
            raise ValueError(f"Missing or negative unit costs for SKUs: {bad}")
    else:
        cost = pd.Series(0.0, index=skus)

    # One SKU at a time: arrays over all SKUs, draws and changes would take gigabytes for large catalogues.
    return pd.DataFrame(
        [
            {"sku": sku}
            | _best_change(
                history, cost[sku], draws[sku].to_numpy(), grid, min_confidence, baseline_periods, hdi_prob
            )
            for sku, history in panel.groupby("sku")
        ]
    )


def _best_change(
    history: pd.DataFrame,
    cost: float,
    elasticity: np.ndarray,
    grid: np.ndarray,
    min_confidence: float,
    baseline_periods: int,
    hdi_prob: float,
) -> dict:
    """Row of :func:`recommend` for one SKU, from its date-sorted ``history``."""
    price = history.loc[~history["promo"], "price"].iloc[-1]
    units = _current_units(history, price, elasticity, baseline_periods)
    base_value = (price - cost) * units

    # Axes: (posterior draw, price change)
    new_prices = price * (1 + grid)
    new_units = units[:, None] * (1 + grid) ** elasticity[:, None]
    gain = (new_prices - cost) * new_units - base_value[:, None]
    expected, confidence = gain.mean(axis=0), (gain > 0).mean(axis=0)

    eligible = (confidence >= min_confidence) & (expected > 0)
    best = np.where(eligible, expected, -np.inf).argmax()
    gain_low, gain_high = _hdi(gain[:, best], hdi_prob)

    hold = {
        "action": "hold",
        "change": 0.0,
        "price": price,
        "new_price": price,
        "units": units.mean(),
        "new_units": units.mean(),
        "base_value": base_value.mean(),
        "gain": 0.0,
        "gain_low": 0.0,
        "gain_high": 0.0,
        "confidence": np.nan,
        "extrapolates": False,
    }
    if not eligible.any():
        return hold
    return hold | {
        "action": "raise" if grid[best] > 0 else "lower",
        "change": grid[best],
        "new_price": new_prices[best],
        "new_units": new_units[:, best].mean(),
        "gain": expected[best],
        "gain_low": gain_low,
        "gain_high": gain_high,
        "confidence": confidence[best],
        "extrapolates": not history["price"].min() <= new_prices[best] <= history["price"].max(),
    }


def _prepare_panel(model: LogLogDemandModel, df: pd.DataFrame, promo_col: str | None) -> pd.DataFrame:
    """Panel from :func:`_load_panel`, strictly validated and sorted by SKU and date."""
    price, quantity = model.price_col, model.quantity_col
    panel = _load_panel(df, sku=model.sku_col, date=model.date_col, price=price, quantity=quantity, promo=promo_col)
    if panel.isna().any(axis=None):
        raise ValueError("df has missing values in the columns used")
    if not np.isfinite(panel["price"]).all() or (panel["price"] <= 0).any():
        raise ValueError(f"Column must be finite and strictly positive: {price!r}")
    if not np.isfinite(panel["quantity"]).all() or (panel["quantity"] < 0).any():
        raise ValueError(f"Column must be finite and not negative (handle returns first): {quantity!r}")
    panel["promo"] = panel["promo"] != 0
    promo_only = sorted(set(panel["sku"]) - set(panel.loc[~panel["promo"], "sku"]))
    if promo_only:
        raise ValueError(f"SKUs without any non-promotional period: {promo_only}")
    return panel.sort_values(["sku", "date"], ignore_index=True)


def _current_units(history: pd.DataFrame, price: float, elasticity: np.ndarray, periods: int) -> np.ndarray:
    """Mean units per period at ``price``, one value per elasticity draw.

    Covers the last ``periods`` calendar periods without a promotion, up to the
    end of the panel. Periods without a row count as zero sales, and units sold
    at another price are converted to ``price`` with the elasticity.
    """
    regular = history[~history["promo"]]
    promo_ages = set(history.loc[history["promo"], "age"]) - set(regular["age"])
    window = [age for age in range(history["age"].max() + 1) if age not in promo_ages][:periods]
    recent = regular[regular["age"].isin(window)]
    log_ratio = np.log(price / recent["price"].to_numpy())
    return np.exp(np.outer(elasticity, log_ratio)) @ recent["quantity"].to_numpy() / len(window)
