import numpy as np
import pandas as pd
import pytest

from pricing_elasticity import data_quality, generate_mock_data


def _sku(name, prices, quantity=10, start=0, promo=0):
    dates = pd.date_range("2025-01-05", periods=60, freq="W-SUN")[start : start + len(prices)]
    return pd.DataFrame({"date": dates, "sku": name, "price": prices, "quantity": quantity, "promo": promo})


GOOD = np.tile([10.0, 11.0, 12.0], 20)


def test_mock_data_is_estimable():
    mock = generate_mock_data(n_skus=5, n_periods=104, random_state=0)
    report = data_quality(mock.data, promo_col="promo")
    assert report.products["estimable"].all() and (report.products["issues"] == "").all()
    assert np.isclose(report.score, 100) and np.isclose(report.estimable_revenue_share, 1)
    assert np.isclose(report.products["revenue_share"].sum(), 1)


def test_each_issue_is_detected():
    promo = np.r_[np.ones(40), np.zeros(20)].astype(int)
    stockout = np.where(np.arange(60) < 20, 0, 10)
    df = pd.concat(
        [
            _sku("good", GOOD, quantity=100),
            _sku("constant", np.full(60, 10.0)),
            _sku("new", GOOD[:10], start=50),
            _sku("promo", GOOD, promo=promo),
            _sku("stockout", GOOD, quantity=stockout),
            _sku("discontinued", GOOD[:40]),
        ]
    )
    report = data_quality(df, promo_col="promo")
    table = report.products.set_index("sku")
    assert table["issues"].to_dict() == {
        "good": "",
        "constant": "few price changes, little price variation",
        "new": "short history",
        "promo": "mostly on promotion",
        "stockout": "periods without sales",
        "discontinued": "periods without sales",
    }
    assert (table["estimable"] == (table["issues"] == "")).all()
    assert table.index[0] == "good" and table.loc["good", "score"] == 100
    assert np.isclose(table.loc["constant", "score"], 60)
    assert np.isclose(table.loc["stockout", "no_sales_share"], 1 / 3)
    assert np.isclose(table.loc["discontinued", "no_sales_share"], 1 / 3)
    assert np.isclose(report.estimable_revenue_share, table.loc["good", "revenue_share"])


def test_price_moves_only_in_promotions():
    """With promo as a control, a single promo price leaves nothing to identify the elasticity."""
    promo = np.tile([0, 0, 1], 20)
    df = _sku("A", np.where(promo == 1, 8.0, 10.0), promo=promo)
    assert not data_quality(df, promo_col="promo").products["estimable"][0]
    assert np.isclose(data_quality(df, promo_col="promo").products["price_sd"][0], 0)


def test_near_identical_prices_count_once():
    df = _sku("A", np.tile([10.0, 10.02, 9.99, 12.0], 15))
    assert data_quality(df).products["n_prices"][0] == 2


def test_missing_values_and_zero_revenue_skus():
    dead = _sku("dead", np.full(60, np.nan), quantity=0)
    report = data_quality(pd.concat([_sku("good", GOOD), dead]))
    table = report.products.set_index("sku")
    assert table.loc["dead", "n_periods"] == 0 and not table.loc["dead", "estimable"]
    assert np.isfinite(table.loc["dead", "score"]) and np.isclose(report.score, 100)


def test_errors():
    df = _sku("A", GOOD)
    with pytest.raises(ValueError, match="aggregate"):
        data_quality(pd.concat([df, df]))
    with pytest.raises(ValueError, match="no periods"):
        data_quality(df.assign(quantity=0))
    with pytest.raises(ValueError, match="empty"):
        data_quality(df.iloc[:0])
    with pytest.raises(KeyError):
        data_quality(df, promo_col="nope")


def test_infinite_prices_count_as_missing():
    prices = GOOD.copy()
    prices[0] = np.inf
    report = data_quality(_sku("A", prices))
    assert report.products["n_periods"][0] == 59
    assert np.isfinite(report.products[["price_sd", "revenue_share", "score"]]).all(axis=None)


def test_nullable_columns():
    df = _sku("A", GOOD).convert_dtypes()
    df.loc[0, ["price", "quantity", "promo"]] = pd.NA
    assert data_quality(df, promo_col="promo").products["n_periods"][0] == 59


@pytest.mark.parametrize("zone", ["UTC", "America/New_York"])
def test_time_zones_do_not_matter(zone):
    df = _sku("A", GOOD)
    aware = df.assign(date=df["date"].dt.tz_localize(zone))
    pd.testing.assert_frame_equal(data_quality(aware).products, data_quality(df).products)
    # Text with changing UTC offsets, as in store exports
    text = aware.assign(date=aware["date"].map(lambda d: d.isoformat()))
    assert data_quality(text).score == 100


@pytest.mark.parametrize("days", [1, 3, 6])
def test_skus_on_different_weekdays(days):
    a, b = _sku("A", GOOD), _sku("B", GOOD)
    b["date"] += pd.Timedelta(days=days)
    report = data_quality(pd.concat([a, b]))
    assert report.products["estimable"].all() and (report.products["no_sales_share"] == 0).all()


def test_monthly_calendar_and_gaps():
    dates = pd.date_range("2022-01-01", periods=36, freq="MS")
    df = pd.DataFrame({"date": dates, "sku": "A", "price": GOOD[:36], "quantity": 5})
    assert data_quality(df).products["no_sales_share"][0] == 0
    assert np.isclose(data_quality(df.drop(index=range(10, 19))).products["no_sales_share"][0], 9 / 36)


def test_promo_flag_formats():
    promo = np.tile([0, 0, 0, 1], 15)
    df = _sku("A", GOOD, promo=promo)
    expected = data_quality(df, promo_col="promo").products
    for flag in (df["promo"].astype(str), df["promo"].astype(bool), df["promo"].astype(bool).astype(object)):
        pd.testing.assert_frame_equal(data_quality(df.assign(promo=flag), promo_col="promo").products, expected)
    with pytest.raises(ValueError, match="boolean or numeric"):
        data_quality(df.assign(promo="yes"), promo_col="promo")
