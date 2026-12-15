"""Check the training data and validate new measurements."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.data_loader import FEATURES, FEATURE_NAMES


def audit_features(features: pd.DataFrame) -> tuple[pd.Series, int]:
    """Count missing entries per field and repeated rows after their first occurrence."""
    return features.isna().sum(), int(features.duplicated().sum())


def validate_training_features(features: pd.DataFrame) -> None:
    if features.columns.tolist() != FEATURE_NAMES:
        raise ValueError("Training data must contain the 13 wine feature columns in source order.")
    if not all(is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All wine feature columns must be numeric.")
    missing, duplicates = audit_features(features)
    if missing.any() or not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Training measurements must be present and finite.")
    if duplicates:
        raise ValueError("Training data contains duplicate chemical profiles.")


def validated_sample(
    values: Mapping[str, float], bounds: pd.DataFrame
) -> pd.DataFrame:
    """Align a complete sample and enforce the model's observed feature ranges."""
    if set(values) != set(FEATURE_NAMES):
        raise ValueError("Enter values for all 13 wine features using the expected field names.")
    row = {}
    for name in FEATURE_NAMES:
        label = FEATURES[name][0]
        try:
            value = float(values[name])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Enter a numeric value for {label}.") from error
        if isinstance(values[name], (bool, np.bool_)) or not np.isfinite(value):
            raise ValueError(f"Enter a finite number for {label}.")
        lower, upper = bounds.loc[name, ["min", "max"]]
        if not lower <= value <= upper:
            raise ValueError(f"{label} must be between {lower:g} and {upper:g}.")
        row[name] = value
    return pd.DataFrame([row], columns=FEATURE_NAMES)
