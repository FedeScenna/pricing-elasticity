import numpy as np
from scipy.stats import expon, norm

from pricing_elasticity.models._summary import _hdi, _matrix_labels, _summarize_draws


def test_hdi():
    # Evenly spaced quantiles instead of random draws: HDI endpoints are noisy in samples.
    quantiles = (np.arange(20_000) + 0.5) / 20_000
    low, high = _hdi(np.column_stack([norm.ppf(quantiles), expon.ppf(quantiles)]), 0.94)
    assert np.allclose(low, [norm.ppf(0.03), 0.0], atol=0.01)
    assert np.allclose(high, [norm.ppf(0.97), expon.ppf(0.94)], atol=0.01)


def test_summarize_draws_long_format():
    rng = np.random.default_rng(0)
    draws = rng.normal(-2.0, 0.1, size=(500, 4))
    draws[:, 1:3] = rng.normal(0.5, 0.1, size=(500, 2))
    products, wrt = _matrix_labels(["A", "B"], ["A", "B"])
    table = _summarize_draws(draws, products, wrt, 0.94)

    assert list(table.columns) == [
        "product", "with_respect_to", "kind", "mean", "sd", "hdi_low", "hdi_high", "prob_elastic", "prob_substitute",
    ]
    assert len(table) == 4
    assert table["kind"].tolist() == ["own", "cross", "cross", "own"]
    own = table[table["kind"] == "own"]
    assert (own["prob_elastic"] > 0.99).all() and own["prob_substitute"].isna().all()
    cross = table[table["kind"] == "cross"]
    assert (cross["prob_substitute"] > 0.99).all() and cross["prob_elastic"].isna().all()
