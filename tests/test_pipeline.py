import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

import src.data_loader as data_loader
from src.clustering import fit_analysis, load_analysis, predict_cluster, save_analysis, select_k
from src.data_loader import FEATURE_NAMES, load_features
from src.preprocessing import audit_features, validate_training_features
from train_model import train_and_export


@pytest.fixture(scope="module")
def features():
    return load_features()


@pytest.fixture(scope="module")
def analysis(features):
    return fit_analysis(features)


def test_dataset_schema_quality_and_descriptions(features):
    assert features.shape == (178, 13)
    assert features.columns.tolist() == FEATURE_NAMES
    assert data_loader.feature_descriptions()["Field"].tolist() == FEATURE_NAMES
    missing, duplicates = audit_features(features)
    assert missing.sum() == 0
    assert duplicates == 0


def test_loader_only_reads_data_field(monkeypatch, features):
    class FeatureOnlyDataset:
        data = features

        @property
        def target(self):
            raise AssertionError("The loader accessed the original labels.")

        @property
        def frame(self):
            raise AssertionError("The loader accessed the combined features and labels frame.")

    monkeypatch.setattr(data_loader, "load_wine", lambda *, as_frame: FeatureOnlyDataset())
    pd.testing.assert_frame_equal(data_loader.load_features(), features)


@pytest.mark.parametrize("problem", ["extra target", "missing", "infinite", "duplicate", "text"])
def test_training_rejects_incompatible_data(features, problem):
    invalid = features.copy()
    if problem == "extra target":
        invalid["target"] = 0
    elif problem == "missing":
        invalid.iloc[0, 0] = np.nan
    elif problem == "infinite":
        invalid.iloc[0, 0] = np.inf
    elif problem == "duplicate":
        invalid.iloc[0] = invalid.iloc[1]
    else:
        invalid["alcohol"] = "text"
    with pytest.raises(ValueError):
        validate_training_features(invalid)


def test_standardized_features_have_unit_variance_and_zero_mean(features, analysis):
    result = analysis.pipeline.named_steps["scaler"].transform(features)
    np.testing.assert_allclose(result.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(result.std(axis=0), 1.0, atol=1e-12)
    assert analysis.pipeline.feature_names_in_.tolist() == FEATURE_NAMES


def test_cluster_selection_and_tie_breaker(analysis):
    candidates = analysis.candidates
    assert list(candidates.index) == list(range(1, 11))
    assert np.isnan(candidates.loc[1, "silhouette"])
    assert candidates.loc[2:, "silhouette"].notna().all()
    assert candidates["inertia"].is_monotonic_decreasing
    assert select_k(candidates) == analysis.metrics["clusters"] == 3
    ties = pd.DataFrame({"silhouette": [0.4, 0.4, np.nan]}, index=[3, 2, 1])
    assert select_k(ties) == 2


def test_metrics_and_pca_use_expected_feature_space(features, analysis):
    x = analysis.pipeline.named_steps["scaler"].transform(features)
    model = analysis.pipeline.named_steps["kmeans"]
    y = analysis.projection["cluster"]
    metrics = analysis.metrics
    assert model.n_features_in_ == 13
    assert metrics["silhouette"] == pytest.approx(silhouette_score(x, y))
    assert metrics["davies_bouldin"] == pytest.approx(davies_bouldin_score(x, y))
    assert metrics["calinski_harabasz"] == pytest.approx(calinski_harabasz_score(x, y))
    assert metrics["inertia"] == pytest.approx(model.inertia_)
    assert sum(metrics["cluster_counts"]) == len(features)
    assert analysis.projection.shape == (178, 3)
    np.testing.assert_allclose(analysis.pca.transform(x), analysis.projection[["PC1", "PC2"]])
    np.testing.assert_allclose(metrics["pca_explained_variance"], analysis.pca.explained_variance_ratio_)
    assert 0 < sum(metrics["pca_explained_variance"]) < 1


def test_repeatable_training_and_centroids(features, analysis):
    repeated = fit_analysis(features)
    pd.testing.assert_frame_equal(repeated.candidates, analysis.candidates)
    pd.testing.assert_frame_equal(repeated.projection, analysis.projection)
    empirical_centers = features.groupby(analysis.projection["cluster"]).mean()
    np.testing.assert_allclose(empirical_centers, analysis.centers)


def test_model_round_trip_and_prediction(features, analysis, tmp_path):
    path = tmp_path / "nested" / "model.joblib"
    save_analysis(analysis, path)
    restored = load_analysis(path)
    np.testing.assert_array_equal(restored.pipeline.predict(features), analysis.projection["cluster"])
    for sample in (0, 65, 150):
        values = features.iloc[sample].to_dict()
        reversed_values = dict(reversed(list(values.items())))
        assert predict_cluster(restored, reversed_values) == analysis.projection.loc[sample, "cluster"]


@pytest.mark.parametrize("value", [None, "text", float("inf"), float("nan"), -1.0, 10000.0, True])
def test_prediction_rejects_invalid_values(features, analysis, value):
    sample = features.median().to_dict()
    sample["alcohol"] = value
    with pytest.raises(ValueError, match="Alcohol"):
        predict_cluster(analysis, sample)


def test_prediction_requires_exactly_the_13_fields(features, analysis):
    sample = features.median().to_dict()
    sample.pop("alcohol")
    with pytest.raises(ValueError, match="all 13"):
        predict_cluster(analysis, sample)
    sample["alcohol"] = 13.0
    sample["target"] = 0
    with pytest.raises(ValueError, match="all 13"):
        predict_cluster(analysis, sample)


def test_training_exports_actual_figures_and_matching_results(tmp_path):
    metrics = train_and_export(tmp_path)
    assert json.loads((tmp_path / "results" / "metrics.json").read_text()) == metrics
    assert load_analysis(tmp_path / "models" / "wine_cluster.joblib").metrics["clusters"] == metrics["clusters"]
    for file in ["candidate_scores.csv", "centroids_original_scale.csv", "centroids_standardized.csv", "pca_assignments.csv"]:
        assert not pd.read_csv(tmp_path / "results" / file).empty
    figures = list((tmp_path / "assets" / "figures").glob("*.png"))
    assert {path.stem for path in figures} == {
        "feature_distributions", "feature_correlations", "cluster_selection", "pca_clusters",
    }
    for path in figures:
        with Image.open(path) as image:
            assert image.width > 500 and image.height > 300
            image.verify()
