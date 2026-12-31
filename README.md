# pricing-elasticity

Bayesian price elasticity of demand estimation with [PyMC](https://www.pymc.io).

`pricing-elasticity` estimates how demand for your products responds to your own prices and to
competitors' prices, with full posterior uncertainty. It then turns those estimates into price
recommendations.

- `LogLogDemandModel`: log-log (constant elasticity) demand, from sales of your own SKUs plus
  optional competitor prices.
- `data_quality()`: which SKUs have enough data to estimate an elasticity.
- `recommend()`: raise, lower or hold the price of each SKU.
- `generate_mock_data()`: simulated data built on the model's own equations, so you can check that
  the model recovers known elasticities before you use it on real data.

---

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Common API](#common-api)
- [Log-log demand model](#log-log-demand-model)
- [Data quality check](#data-quality-check)
- [Price recommendations](#price-recommendations)
- [Mock data generator](#mock-data-generator)
- [Interpreting the output](#interpreting-the-output)
- [Diagnostics and tips](#diagnostics-and-tips)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations and roadmap](#limitations-and-roadmap)
- [References](#references)
- [License](#license)

---

## Installation

PyMC needs a C compiler for fast sampling. On Windows the easiest route is a conda-forge
environment:

```bash
conda create -n pricing -c conda-forge python=3.12 pymc pytest
```

```bash
conda activate pricing
```

Then install the package in editable mode from the repository root:

```bash
pip install -e .
```

**Requirements:** Python ≥ 3.10, `pymc>=5.16`, `arviz`, `numpy`, `pandas`.

> **Windows note:** PyMC samples chains in subprocesses, so scripts that call `.fit()` must put
> their code under `if __name__ == "__main__":` (see [examples/](examples)).

---

## Quickstart

```python
from pricing_elasticity import LogLogDemandModel, generate_mock_data

# 8 SKUs, each with 2 competitors, 2 years of weekly data
mock = generate_mock_data(n_skus=8, n_competitors=2, n_periods=104, random_state=42)

model = LogLogDemandModel(control_cols=["promo"], seasonality_order=2)
model.fit(mock.data, draws=1000, tune=1000, chains=4, random_seed=42)

print(model.summary())  # convergence diagnostics
estimates = model.elasticities().merge(mock.elasticities, on=["product", "with_respect_to", "kind"])
print(estimates[["product", "with_respect_to", "mean", "hdi_low", "hdi_high", "true_elasticity"]])
```

---

## Common API

`LogLogDemandModel` subclasses `DemandModel`, the base class to extend with other models:

```python
model = LogLogDemandModel(**options, priors={...})   # priors override the class DEFAULT_PRIORS
model.build_model(df)        # -> pm.Model, without sampling
model.fit(df, draws=1000, tune=1000, chains=4, target_accept=None, random_seed=None,
          initvals=None, **sample_kwargs)          # -> self; extra kwargs go to pm.sample
model.summary(var_names=None)                      # arviz summary (mean, HDI, R-hat, ESS)
model.elasticities(hdi_prob=0.94)                  # long table, see below
model.elasticity_matrix()                          # posterior means, product x price-of
model.model_                 # the PyMC model
model.idata_                 # arviz InferenceData with the posterior
```

`elasticities()` returns a long-format table:

| Column | Meaning |
|---|---|
| `product` | Product whose demand responds |
| `with_respect_to` | Product (or competitor price column) whose price changes |
| `kind` | `"own"` or `"cross"` |
| `mean`, `sd` | Posterior mean and standard deviation |
| `hdi_low`, `hdi_high` | Highest-density interval (default 94%) |
| `prob_elastic` | Own rows only: P(elasticity < −1), so a price cut raises revenue |
| `prob_substitute` | Cross rows only: P(cross elasticity > 0), so the products are substitutes |

To see every option and prior, check `Model.DEFAULT_PRIORS` and the class docstrings.

---

## Log-log demand model

**Data:** a long panel with one row per SKU and period.

| Column | Required | Description |
|---|---|---|
| `sku` | yes | Product identifier |
| `price` | yes | Own price, > 0 |
| `quantity` | yes | Units sold, > 0 |
| `competitor_<k>_price` | no | Price of the k-th competitor of this SKU, > 0 (auto-detected) |
| controls, e.g. `promo` | no | Extra regressors passed via `control_cols` |
| `date` | if seasonality | Used for yearly Fourier terms |

**Model:**

```
log Q[i,t] ~ Normal(mu[i,t], sigma)
mu[i,t] = intercept[i]
          + elasticity[i] * log P[i,t]
          + sum_k cross_elasticity[i,k] * log C[i,k,t]
          + controls[t] @ control_coef
          + fourier[t] @ seasonality_coef
```

- Log prices are centred per SKU. This doesn't change the elasticities but helps sampling.
- With `hierarchical=True` (the default), own and cross elasticities are partially pooled across
  SKUs. SKUs with little price variation then borrow strength from the rest of the portfolio.
- Control and seasonality coefficients are shared across SKUs.

**Main options:** `sku_col`, `price_col`, `quantity_col`, `competitor_price_cols` (`None` =
auto-detect, `[]` = own price only), `control_cols`, `date_col`, `seasonality_order`,
`hierarchical`, `priors`.

The function API from version 0.1 still works: `build_log_log_model`, `fit_log_log_model`,
`summarize_elasticities` and `summarize_cross_elasticities`.

---

## Data quality check

`data_quality()` tells you, before fitting, which SKUs have enough information to estimate an
elasticity. It accepts raw panels, including zero and missing quantities.

```python
from pricing_elasticity import data_quality

report = data_quality(df, promo_col="promo")
report.products                  # one row per SKU: score, estimable, issues, ...
report.score                     # revenue-weighted score, 0-100
report.estimable_revenue_share   # share of revenue from SKUs that pass every check
```

| Check | Default threshold | Failing it means |
|---|---|---|
| Periods with sales | `min_periods=26` | Short history |
| Distinct regular prices | `min_prices=3` | Few price changes |
| Spread of the log price, promotions aside | `min_price_sd=0.02` | Little price variation |
| Share of periods on promotion | `max_promo_share=0.5` | Mostly on promotion |
| Share of periods without sales | `max_no_sales_share=0.2` | Possible stock-outs or a discontinued product |

The thresholds are rules of thumb and can all be changed. The log-log model needs positive
quantities, so drop periods without sales before fitting.

---

## Price recommendations

`recommend()` turns a fitted `LogLogDemandModel` into a price action per SKU, using the full
posterior of the own-price elasticity:

```python
from pricing_elasticity import recommend

actions = recommend(model, df, unit_costs={"SKU_001": 4.2, "SKU_002": 11.0}, promo_col="promo")
print(actions[["sku", "action", "change", "new_price", "gain", "gain_low", "gain_high", "confidence"]])
```

- **Guardrail:** only the relative changes in `changes` (default ±5%, ±10%, ±15%) are considered.
- **Confidence:** a change must have at least `min_confidence` (default 80%) probability of
  improving profit. Of those, the one with the largest expected gain wins; otherwise the action is
  `hold`.
- **Amounts** are per period of `df` (per week for weekly data). They start from the latest regular
  price and the mean units of the last `baseline_periods=8` periods, converted to that price.
- **Periods without sales** count as zero, whether their rows are present or dropped. A SKU with no
  sales in the baseline periods is held. The last date in `df` is taken as today.
- `df` needs one row per SKU and period, with returns already netted out or removed.
- Use `objective="revenue"` when you have no unit costs.
- `extrapolates=True` flags a new price outside the range observed for that SKU.

With constant elasticity, inelastic products (elasticity above −1) always look better at a higher
price, so they reach the largest allowed increase. Treat it as a step to test, not as the optimal
price. Competitor reactions and substitution between your own SKUs are not modelled.

---

## Mock data generator

`generate_mock_data()` simulates log-log demand for SKUs with competitor prices, promotions and
seasonality. Notable options: `n_skus`, `n_competitors`, `n_periods`, `price_correlation`,
`promo_lift`.

It returns `MockData(data, elasticities, params)`:

- `data`: a DataFrame ready to pass to the model.
- `elasticities`: the true elasticities, in the same format as `model.elasticities()`, with a
  `true_elasticity` column.
- `params`: all other true parameters (base prices and demand, promotion lift, seasonality, ...).

---

## Interpreting the output

- **Own-price elasticity −1.5:** a 1% price increase lowers that product's demand by about 1.5%.
  Below −1, demand is elastic and a price cut raises revenue (`prob_elastic`).
- **Cross-price elasticity +0.4:** a 1% increase in the *other* product's price raises this
  product's demand by about 0.4%. The products are substitutes (`prob_substitute`).
- **Intervals:** the HDI columns give the range of plausible values. Wide intervals usually mean
  there is too little price variation in the data.

---

## Diagnostics and tips

- Always check `model.summary()`: `r_hat` should be ≈ 1.00 and `ess_bulk` in the hundreds or more.
  Look for divergence warnings from PyMC.
- For a quicker sampler, use `model.fit(df, nuts_sampler="nutpie")`. This needs
  `conda install -c conda-forge nutpie`.
- **Log-log:** scale continuous controls before passing them, and include promotions as a
  control. Otherwise their volume lift is attributed to the price discount.
- **No C compiler?** Setting the environment variable `PYTENSOR_FLAGS=mode=NUMBA` before importing the
  package is much faster than the pure-Python fallback.

---

## Project structure

```
src/pricing_elasticity/
├── __init__.py            # public API
├── features.py            # fourier_features, competitor_price_columns
├── _panel.py              # input cleaning shared by the two functions below
├── quality.py             # data_quality
├── recommendation.py      # recommend
├── data/
│   ├── _common.py         # MockData, helpers
│   └── loglog.py          # generate_mock_data
└── models/
    ├── base.py            # DemandModel base class
    ├── _summary.py        # HDI and elasticity-table helpers
    └── loglog.py          # LogLogDemandModel (+ function API)
examples/                  # quickstart.py
tests/                     # pytest suite
```

---

## Testing

Fast tests cover the generator, model construction, data quality and recommendations:

```bash
pytest -m "not slow"
```

The full suite also runs short MCMC fits that check parameter recovery:

```bash
pytest
```

Run the example:

```bash
python examples/quickstart.py
```

---

## Limitations and roadmap

- No `predict()` yet.
- No plotting helpers yet.
- The log-log model does not estimate cross effects *between your own SKUs*, only from competitor
  prices.

---

## References

- [PyMC documentation](https://www.pymc.io/projects/docs/en/stable/)

---

## License

Copyright 2026 Federico Scenna. Licensed under the [Apache License, Version 2.0](LICENSE); see
also [NOTICE](NOTICE).
