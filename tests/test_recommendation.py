import arviz as az
import numpy as np
import pandas as pd
import pytest

from pricing_elasticity import LogLogDemandModel, recommend

COSTS = {"A": 5.0, "B": 5.0}


@pytest.fixture
def panel():
    dates = pd.date_range("2025-01-05", periods=12, freq="W-SUN")
    frames = [
        pd.DataFrame({"date": dates, "sku": sku, "price": 10.0, "quantity": 100, "promo": 0}) for sku in ("A", "B")
    ]
    return pd.concat(frames, ignore_index=True)


def _fitted(df, draws_by_sku):
    """A model with a hand-written posterior, so the right answer is known exactly."""
    model = LogLogDemandModel()
    model.inputs_ = model._prepare_inputs(df)
    draws = np.column_stack([draws_by_sku[s] for s in model.inputs_.skus])[None]
    model.idata_ = az.from_dict(posterior={"elasticity": draws}, dims={"elasticity": ["sku"]})
    return model


def _constant(a, b, n=200):
    return {"A": np.full(n, a), "B": np.full(n, b)}


def test_known_optimum(panel):
    # Margin is 50%: the profit-maximising elasticity is -2, so A should go up and B down.
    result = recommend(_fitted(panel, _constant(-0.5, -4.0)), panel, COSTS).set_index("sku")
    assert result["action"].to_dict() == {"A": "raise", "B": "lower"}
    assert result.loc["A", "change"] == 0.15
    assert np.isclose(result.loc["A", "new_price"], 11.5)
    assert np.isclose(result.loc["A", "new_units"], 100 * 1.15**-0.5)
    assert np.isclose(result.loc["A", "gain"], 6.5 * 100 * 1.15**-0.5 - 500)

    # B: brute force over the same grid
    grid = np.array([-0.15, -0.10, -0.05])
    profit = (10 * (1 + grid) - 5) * 100 * (1 + grid) ** -4.0
    assert np.isclose(result.loc["B", "change"], grid[profit.argmax()])
    assert np.isclose(result.loc["B", "gain"], profit.max() - 500)
    assert result["extrapolates"].all()


def test_holds_at_optimum_and_when_uncertain(panel):
    rng = np.random.default_rng(0)
    model = _fitted(panel, {"A": np.full(1000, -2.0), "B": rng.normal(-2.0, 1.5, 1000)})
    result = recommend(model, panel, COSTS)
    assert result["action"].tolist() == ["hold", "hold"]
    assert (result["new_price"] == result["price"]).all()
    assert (result["new_units"] == result["units"]).all()
    assert (result[["gain", "gain_low", "gain_high"]] == 0).all(axis=None)
    assert result["confidence"].isna().all() and not result["extrapolates"].any()


def test_min_confidence_is_respected(panel):
    # 70% of the draws favour raising the price.
    draws = np.r_[np.full(700, -0.5), np.full(300, -3.0)]
    model = _fitted(panel, {"A": draws, "B": draws})
    assert (recommend(model, panel, COSTS)["action"] == "hold").all()
    loose = recommend(model, panel, COSTS, min_confidence=0.6)
    assert (loose["action"] == "raise").all()
    assert np.allclose(loose["confidence"], 0.7)


def test_revenue_objective_ignores_costs(panel):
    result = recommend(_fitted(panel, _constant(-0.5, -1.5)), panel, objective="revenue")
    assert result["action"].tolist() == ["raise", "lower"]
    assert np.allclose(result["base_value"], 1000)


def test_baseline_uses_recent_regular_periods(panel):
    panel.loc[panel["date"] < panel["date"].max() - pd.Timedelta(weeks=3), "price"] = 20.0
    last = panel["date"] == panel["date"].max()
    panel.loc[last, ["price", "quantity", "promo"]] = [6.0, 900, 1]
    shuffled = panel.sample(frac=1, random_state=0)
    # Day-first text dates would sort wrongly as strings.
    shuffled["date"] = shuffled["date"].dt.strftime("%b %d %Y")
    model = _fitted(panel, _constant(-0.5, -0.5))
    result = recommend(model, shuffled, COSTS, promo_col="promo", baseline_periods=3)
    assert np.allclose(result["price"], 10.0) and np.allclose(result["units"], 100)
    assert not result["extrapolates"].any()  # 11.5 lies within the observed 6-20


def test_sku_subset_uses_its_own_draws(panel):
    model = _fitted(panel, _constant(-0.5, -4.0))
    result = recommend(model, panel[panel["sku"] == "B"], COSTS)
    assert result[["sku", "action"]].to_numpy().tolist() == [["B", "lower"]]


def test_errors(panel):
    model = _fitted(panel, _constant(-0.5, -4.0))
    with pytest.raises(RuntimeError, match="not fitted"):
        recommend(LogLogDemandModel(), panel, COSTS)
    with pytest.raises(TypeError, match="LogLogDemandModel"):
        recommend(object(), panel, COSTS)
    with pytest.raises(ValueError, match="unit_costs is required"):
        recommend(model, panel)
    with pytest.raises(ValueError, match=r"unit costs for SKUs: \['B'\]"):
        recommend(model, panel, {"A": 5.0})
    with pytest.raises(ValueError, match="not in the fitted model"):
        recommend(model, panel.replace({"sku": {"B": "C"}}), {"A": 5.0, "C": 5.0})
    with pytest.raises(ValueError, match="objective"):
        recommend(model, panel, COSTS, objective="units")
    with pytest.raises(ValueError, match="changes"):
        recommend(model, panel, COSTS, changes=[0.0])
    with pytest.raises(ValueError, match="non-promotional"):
        recommend(model, panel.assign(promo=1), COSTS, promo_col="promo")
    with pytest.raises(KeyError):
        recommend(model, panel.drop(columns="date"), COSTS)


def test_starts_from_the_latest_price(panel):
    """After 10 -> 20 the baseline is the new price, with older units converted to it."""
    recent = panel["date"] > panel["date"].max() - pd.Timedelta(weeks=3)
    panel.loc[recent, "price"] = 20.0
    panel["quantity"] = np.where(recent, 12.5, 100.0)  # exactly elasticity -3
    result = recommend(_fitted(panel, _constant(-3.0, -3.0)), panel, COSTS)
    assert np.allclose(result["price"], 20) and np.allclose(result["units"], 12.5)
    assert np.allclose(result["new_price"], 20 * (1 + result["change"]))


def test_dropped_zero_sales_rows_do_not_change_the_result(panel):
    panel["quantity"] = np.where(panel.groupby("sku").cumcount() % 4 == 0, 100, 0)
    model = _fitted(panel.assign(quantity=1), _constant(-0.5, -4.0))
    # Another SKU keeps the calendar complete.
    keep = panel["quantity"].gt(0) | panel["sku"].eq("A")
    full, dropped = recommend(model, panel, COSTS), recommend(model, panel[keep], COSTS)
    assert np.allclose(full["units"], 25)
    pd.testing.assert_frame_equal(full, dropped)


def test_discontinued_sku_is_held(panel):
    model = _fitted(panel, _constant(-0.5, -0.5))
    df = panel[(panel["sku"] == "B") | (panel["date"] < panel["date"].min() + pd.Timedelta(weeks=4))]
    result = recommend(model, df, COSTS, baseline_periods=4).set_index("sku")
    assert result["action"].to_dict() == {"A": "hold", "B": "raise"}
    assert result.loc["A", "units"] == 0 and result.loc["A", "gain"] == 0


def test_long_promotion_falls_back_to_earlier_regular_periods(panel):
    promo = panel["date"] > panel["date"].max() - pd.Timedelta(weeks=9)
    panel.loc[promo, ["price", "quantity", "promo"]] = [6.0, 900, 1]
    result = recommend(_fitted(panel, _constant(-0.5, -0.5)), panel, COSTS, promo_col="promo")
    assert np.allclose(result["price"], 10) and np.allclose(result["units"], 100)


def test_rejects_duplicates_and_bad_quantities(panel):
    model = _fitted(panel, _constant(-0.5, -4.0))
    with pytest.raises(ValueError, match="aggregate"):
        recommend(model, pd.concat([panel, panel]), COSTS)
    for bad in (-5.0, np.inf):
        with pytest.raises(ValueError, match="not negative"):
            recommend(model, panel.assign(quantity=bad), COSTS)


def test_accepts_categorical_skus_text_promos_and_time_zones(panel):
    model = _fitted(panel, _constant(-0.5, -4.0))
    expected = recommend(model, panel[panel["sku"] == "B"], COSTS, promo_col="promo")
    odd = panel.assign(
        sku=panel["sku"].astype("category"), promo=panel["promo"].astype(str), date=panel["date"].dt.tz_localize("UTC")
    )
    result = recommend(model, odd[odd["sku"] == "B"], COSTS, promo_col="promo")
    pd.testing.assert_frame_equal(result, expected)
