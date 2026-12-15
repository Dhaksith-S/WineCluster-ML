"""Load and describe the chemical measurements bundled with scikit-learn."""

import pandas as pd
from sklearn.datasets import load_wine

FEATURES = {
    "alcohol": ("Alcohol", "Alcohol content of the wine."),
    "malic_acid": ("Malic acid", "An organic acid that contributes to tartness."),
    "ash": ("Ash", "Inorganic residue remaining after combustion."),
    "alcalinity_of_ash": ("Alcalinity of ash", "An alkalinity measurement of the ash."),
    "magnesium": ("Magnesium", "Amount of the mineral magnesium."),
    "total_phenols": ("Total phenols", "Aggregate measurement of phenolic compounds."),
    "flavanoids": ("Flavonoids", "A subgroup of phenolic compounds. The source field is spelled flavanoids."),
    "nonflavanoid_phenols": ("Nonflavonoid phenols", "Phenolic compounds outside the flavonoid subgroup."),
    "proanthocyanins": ("Proanthocyanins", "A group of tannin-related phenolic compounds."),
    "color_intensity": ("Color intensity", "Strength of the observed color."),
    "hue": ("Hue", "An optical measurement of color tone."),
    "od280/od315_of_diluted_wines": ("OD280/OD315", "Ratio of optical densities at 280 and 315 nm in diluted wine."),
    "proline": ("Proline", "Amount of the amino acid proline."),
}

FEATURE_NAMES = list(FEATURES)


def load_features() -> pd.DataFrame:
    """Use the feature-only data field. The combined frame includes the target."""
    return load_wine(as_frame=True).data


def feature_descriptions() -> pd.DataFrame:
    """Describe every feature using the dataset's original field names."""
    rows = [
        {"Field": name, "Feature": label, "Description": description}
        for name, (label, description) in FEATURES.items()
    ]
    return pd.DataFrame(rows)
