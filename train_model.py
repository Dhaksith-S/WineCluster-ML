"""Train WineCluster and export the model, metrics, tables, and figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from src.clustering import PROJECT_ROOT, fit_analysis, save_analysis
from src.data_loader import load_features
from src.preprocessing import audit_features
from src.visualization import cluster_figure, correlation_figure, distribution_figure, selection_figure


def train_and_export(output_root: Path = PROJECT_ROOT) -> dict:
    features = load_features()
    analysis = fit_analysis(features)
    results = output_root / "results"
    images = output_root / "assets" / "figures"
    results.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)

    missing, duplicates = audit_features(features)
    metrics = {
        **analysis.metrics,
        "missing_values": int(missing.sum()),
        "duplicate_rows": duplicates,
    }
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    analysis.candidates.to_csv(results / "candidate_scores.csv", float_format="%.8f")
    analysis.centers.to_csv(results / "centroids_original_scale.csv", float_format="%.8f")
    analysis.standardized_centers.to_csv(results / "centroids_standardized.csv", float_format="%.8f")
    analysis.projection.to_csv(results / "pca_assignments.csv", float_format="%.8f")

    for filename, make_figure, data in [
        ("feature_distributions.png", distribution_figure, features),
        ("feature_correlations.png", correlation_figure, features),
        ("cluster_selection.png", selection_figure, analysis),
        ("pca_clusters.png", cluster_figure, analysis),
    ]:
        figure = make_figure(data)
        try:
            figure.savefig(images / filename, dpi=155, facecolor="white")
        finally:
            plt.close(figure)
    save_analysis(analysis, output_root / "models" / "wine_cluster.joblib")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_and_export(), indent=2))
