"""Bayesian price elasticity of demand estimation with PyMC."""

from pricing_elasticity.data import MockData, generate_mock_data
from pricing_elasticity.features import competitor_price_columns, fourier_features
from pricing_elasticity.models import (
    DemandModel,
    LogLogDemandModel,
    build_log_log_model,
    fit_log_log_model,
    summarize_cross_elasticities,
    summarize_elasticities,
)
from pricing_elasticity.quality import DataQualityReport, data_quality
from pricing_elasticity.recommendation import recommend

__all__ = [
    "DataQualityReport",
    "DemandModel",
    "LogLogDemandModel",
    "MockData",
    "build_log_log_model",
    "competitor_price_columns",
    "data_quality",
    "fit_log_log_model",
    "fourier_features",
    "generate_mock_data",
    "recommend",
    "summarize_cross_elasticities",
    "summarize_elasticities",
]

__version__ = "0.2.0"
