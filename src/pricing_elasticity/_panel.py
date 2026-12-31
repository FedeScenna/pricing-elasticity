"""Input cleaning shared by :func:`data_quality` and :func:`recommend`."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

_MONTH = pd.Timedelta(days=365.2425 / 12)


def _load_panel(
    df: pd.DataFrame, *, sku: str, date: str, price: str, quantity: str, promo: str | None = None
) -> pd.DataFrame:
    """Copy of ``df`` with the columns ``sku, date, price, quantity, promo, age``.

    ``age`` counts the periods from each row to the last date of ``df``. Missing
    or invalid prices, quantities and promo flags are left as they are (NaN or
    infinite) for the caller to handle; ``promo`` is 0 when no column is given.
    """
    required = [sku, price, quantity, date] + ([promo] if promo else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    if df.empty:
        raise ValueError("df is empty")

    panel = pd.DataFrame(
        {
            "sku": df[sku].to_numpy(),
            "date": _parse_dates(df[date]).to_numpy(),
            "price": _to_float(df[price]),
            "quantity": _to_float(df[quantity]),
            "promo": _promo_flag(df[promo]) if promo else 0.0,
        }
    )
    if panel[["sku", "date"]].isna().any(axis=None):
        raise ValueError("SKU and date columns must not contain missing values")
    if panel.duplicated(["sku", "date"]).any():
        raise ValueError("df must have at most one row per SKU and period; aggregate it first")
    panel["age"] = _periods_before(panel["date"], panel["date"].max(), _period_length(panel["sku"], panel["date"]))
    return panel


def _parse_dates(values: pd.Series) -> pd.Series:
    """Naive timestamps. Time-zone-aware dates keep their local time, mixed UTC offsets become UTC."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            dates = pd.to_datetime(values)
        mixed_offsets = not pd.api.types.is_datetime64_any_dtype(dates)
    except ValueError:  # pandas 3 raises on mixed offsets; other errors are raised again below
        mixed_offsets = True
    if mixed_offsets:
        dates = pd.to_datetime(values, utc=True)
    return dates.dt.tz_localize(None)


def _to_float(values: pd.Series) -> np.ndarray:
    """Float array with every kind of missing value as NaN."""
    return pd.to_numeric(values).to_numpy(dtype=float, na_value=np.nan)


def _promo_flag(values: pd.Series) -> np.ndarray:
    """Float array of a promotion flag given as numbers, booleans or numeric text."""
    try:
        return _to_float(values)
    except (TypeError, ValueError) as err:
        raise ValueError(f"Promotion column {values.name!r} must be boolean or numeric (0 = no promotion)") from err


def _period_length(sku: pd.Series, date: pd.Series) -> pd.Timedelta:
    """Usual spacing between a SKU's consecutive dates.

    Gaps are measured within SKUs because calendars may not line up between
    them. Only the short gaps are averaged, since the long ones are missing
    periods; the 5% quantile keeps a few stray dates from setting the scale.
    """
    ordered = pd.DataFrame({"sku": sku, "date": date}).sort_values(["sku", "date"])
    gaps = ordered.groupby("sku")["date"].diff().dropna()
    if gaps.empty:  # no SKU has two dates
        gaps = ordered["date"].drop_duplicates().sort_values().diff().dropna()
    if gaps.empty:
        return pd.Timedelta(days=1)
    shortest = gaps.quantile(0.05, interpolation="higher")
    regular = gaps[(gaps >= shortest) & (gaps < 1.5 * shortest)]
    length = regular.mean()
    # Uneven gaps of about a month (or several) are calendar months: use their
    # exact average so that the count does not drift over long histories.
    months = round(length / _MONTH)
    if months >= 1 and regular.nunique() > 1 and abs(length / (months * _MONTH) - 1) < 0.05:
        return months * _MONTH
    return length


def _periods_before(date: pd.Series, last: pd.Timestamp, length: pd.Timedelta) -> pd.Series:
    """Whole periods from ``date`` to ``last``. The margin absorbs the uneven length of months."""
    return np.floor((last - date) / length + 0.1).astype(int)
