"""Synthetic data generator for the demand model."""

from pricing_elasticity.data._common import MockData
from pricing_elasticity.data.loglog import generate_mock_data

__all__ = ["MockData", "generate_mock_data"]
