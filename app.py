"""Streamlit dashboard for exploring and predicting wine clusters."""

import pandas as pd
import streamlit as st

from src.clustering import (
    MODEL_PATH,
    PROJECT_ROOT,
    Analysis,
    describe_cluster,
    fit_analysis,
    load_analysis,
    predict_cluster,
)
from src.data_loader import FEATURES, FEATURE_NAMES, feature_descriptions, load_features
from src.preprocessing import audit_features
from src.visualization import (
    cluster_color,
    interactive_centers,
    interactive_correlation,
    interactive_counts,
    interactive_distribution,
    interactive_pca,
    interactive_selection,
)


@st.cache_data
def dataset() -> pd.DataFrame:
    return load_features()


@st.cache_resource
def dashboard_analysis(artifact_version: int | None) -> Analysis:
    if artifact_version is None:
        return fit_analysis(dataset())
    return load_analysis()


def chart(figure, key: str) -> None:
    st.plotly_chart(
        figure, key=key, theme=None, use_container_width=True,
        config={"displaylogo": False, "scrollZoom": False},
    )


def intro(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def overview(features: pd.DataFrame, analysis: Analysis) -> None:
    metrics = analysis.metrics
    text, data = st.columns([0.94, 1.06], gap="large", vertical_alignment="center")
    with text:
        st.title("Wine clustering from chemical profiles")
        st.html(
            '<p class="hero-intro">Explore the groups that emerge when K-Means compares '
            'the chemical measurements of wines in the UCI Wine dataset.</p>'
        )
        st.caption("Unsupervised learning finds structure in measurements without using labels.")
    with data, st.container(border=True, key="overview_chart"):
        st.subheader("Cluster map")
        chart(interactive_pca(analysis, height=315), "overview_pca")
        st.caption("Two principal components summarize the 13 standardized measurements.")

    labels = ["Wine samples", "Chemical features", "Selected clusters", "Silhouette score"]
    values = [len(features), features.shape[1], metrics["clusters"], f'{metrics["silhouette"]:.4f}']
    for column, label, value in zip(st.columns(4), labels, values):
        column.metric(label, value)

    st.header("Analysis workflow")
    st.html(
        '<ol class="workflow">'
        '<li><strong>Explore</strong><span>Audit the 13 measurements.</span></li>'
        '<li><strong>Standardize</strong><span>Put features on a common scale.</span></li>'
        '<li><strong>Cluster</strong><span>Compare K values and fit K-Means.</span></li>'
        '<li><strong>Interpret</strong><span>Inspect PCA and centroid profiles.</span></li>'
        '</ol>'
    )


def dataset_explorer(features: pd.DataFrame, analysis: Analysis) -> None:
    intro("Dataset Explorer", "Inspect the measurements, audit the data, and explore feature relationships.")
    missing, duplicates = audit_features(features)
    for column, label, value in zip(
        st.columns(4), ["Samples", "Numerical features", "Missing values", "Duplicate rows"],
        [len(features), features.shape[1], int(missing.sum()), duplicates],
    ):
        column.metric(label, value)

    records, audit, distributions, correlations = st.tabs(
        ["Measurements", "Data audit", "Distributions", "Correlations"]
    )
    with records:
        st.subheader("Measurements")
        st.caption("The scikit-learn copy of the UCI Wine dataset contains measurements of wines from one Italian region.")
        st.dataframe(features, height=332)
        st.subheader("Feature descriptions")
        st.dataframe(feature_descriptions(), hide_index=True)
    with audit:
        st.subheader("Missing values by feature")
        st.dataframe(missing.rename("Missing").to_frame())
        st.caption(f"Duplicate chemical profiles after their first occurrence: {duplicates}.")
        st.subheader("Descriptive statistics")
        st.dataframe(features.describe().T.round(3))
    with distributions:
        st.subheader("Feature distribution")
        name = st.selectbox("Chemical feature", FEATURE_NAMES, format_func=lambda name: FEATURES[name][0])
        chart(interactive_distribution(features, name), "feature_histogram")
    with correlations:
        st.subheader("Pearson correlation")
        chart(interactive_correlation(features), "feature_correlation")
        st.caption("Pearson r ranges from −1 to +1 and measures the direction and strength of a linear relationship.")


def model_analysis(features: pd.DataFrame, analysis: Analysis) -> None:
    metrics = analysis.metrics
    k = metrics["clusters"]
    intro("Model Analysis", "Compare the candidate cluster counts and inspect the selected model.")
    labels = ["Silhouette score", "Davies–Bouldin index", "Calinski–Harabasz score", "Inertia"]
    values = [
        f'{metrics["silhouette"]:.4f}', f'{metrics["davies_bouldin"]:.4f}',
        f'{metrics["calinski_harabasz"]:.2f}', f'{metrics["inertia"]:.2f}',
    ]
    for column, label, value in zip(st.columns(4), labels, values):
        column.metric(label, value)
    st.markdown(
        "K-Means assigns each wine to the nearest centroid, then updates each centroid "
        "to the mean of its assigned samples. StandardScaler puts the measurements on comparable scales."
    )
    elbow, silhouette = st.columns(2, gap="large")
    with elbow, st.container(border=True):
        st.subheader("Elbow method")
        chart(interactive_selection(analysis, "inertia"), "elbow_curve")
        st.caption("Inertia is the sum of squared distances to the assigned centroids.")
    with silhouette, st.container(border=True):
        st.subheader("Silhouette analysis")
        chart(interactive_selection(analysis, "silhouette"), "silhouette_curve")
        st.caption("Higher silhouette scores indicate stronger separation relative to within-cluster distances.")
    runner_up = analysis.candidates["silhouette"].drop(index=k).nlargest(1)
    st.markdown(
        f"**Selected K = {k}.** It has the highest average silhouette among K = 2–10 "
        f"({metrics['silhouette']:.4f}). K = {runner_up.index[0]} is next ({runner_up.iloc[0]:.4f}). "
        "The elbow curve shows how quickly inertia falls as K increases."
    )
    first, second = metrics["pca_explained_variance"]
    st.subheader("PCA explained variance")
    for column, label, ratio in zip(st.columns(3), ["PC1", "PC2", "Two components"], [first, second, first + second]):
        column.metric(label, f"{ratio:.2%}")
    st.caption("Clustering and all four evaluation metrics use the full standardized feature space.")
    with st.expander("Candidate scores and metric definitions"):
        st.dataframe(analysis.candidates.round(4))
        st.markdown(
            "A lower Davies–Bouldin index indicates more compact, better separated clusters. "
            "A higher Calinski–Harabasz score indicates greater between-cluster dispersion "
            "relative to within-cluster dispersion. These internal metrics use the fitted samples."
        )


def cluster_visualization(features: pd.DataFrame, analysis: Analysis) -> None:
    intro("Cluster Visualization", "Compare the locations, sizes, and chemical profiles of the discovered groups.")
    map_column, profile_column = st.columns([1.62, 1], gap="large")
    with map_column, st.container(border=True):
        st.subheader("PCA cluster map")
        chart(interactive_pca(analysis, 385), "cluster_map")
        st.caption("Hover over a point to inspect it. Use the legend to show or hide a cluster.")
    with profile_column, st.container(border=True):
        st.subheader("Samples per cluster")
        chart(interactive_counts(analysis), "cluster_counts")
        for cluster, count in enumerate(analysis.metrics["cluster_counts"]):
            color = cluster_color(cluster)
            st.markdown(
                f'<span class="cluster-dot" style="background:{color}"></span>'
                f"<strong>Cluster {cluster} ({count})</strong> — {describe_cluster(analysis, cluster)}",
                unsafe_allow_html=True,
            )
    st.subheader("Chemical characteristics by cluster")
    st.caption("Centroids show each cluster’s average profile in standard deviations from the overall mean.")
    chart(interactive_centers(analysis), "centroid_comparison")
    with st.expander("Centroids in original measurement scales"):
        st.dataframe(analysis.centers.round(3))
    st.info("Cluster membership describes chemical similarity only. It does not establish quality, price, or wine category.")


def cluster_prediction(features: pd.DataFrame, analysis: Analysis) -> None:
    intro("Cluster Prediction", "Enter 13 measurements to find the closest cluster in standardized feature space.")
    st.caption("Defaults come from the dataset medians. Use the source measurement scales and the ranges shown for each field.")
    defaults = features.median()
    with st.form("wine_measurements"):
        columns = st.columns(3, gap="medium")
        values = {}
        for index, (name, (label, description)) in enumerate(FEATURES.items()):
            minimum, maximum = analysis.bounds.loc[name, ["min", "max"]]
            with columns[index % len(columns)]:
                values[name] = st.number_input(
                    label, key=f"predict_{name}", value=float(defaults[name]),
                    step=0.01, format="%.3f",
                    help=f"{description} Observed range {minimum:g} to {maximum:g}.",
                )
        submitted = st.form_submit_button("Predict cluster", type="primary")
    if submitted:
        try:
            cluster = predict_cluster(analysis, values)
        except ValueError as error:
            st.error(str(error))
            return
        count = analysis.metrics["cluster_counts"][cluster]
        st.success(f"Predicted cluster: {cluster}")
        st.markdown(f"**Cluster {cluster} has {count} training samples.** {describe_cluster(analysis, cluster)}")
        st.caption("This is the nearest chemical profile in the model. It does not indicate quality, price, or wine category.")


def about_project(features: pd.DataFrame, analysis: Analysis) -> None:
    intro("About Project", "A Corizo machine learning major project on unsupervised learning.")
    st.subheader("Abstract")
    abstract = (PROJECT_ROOT / "ABSTRACT.md").read_text(encoding="utf-8")
    st.markdown(abstract.split("\n", maxsplit=1)[1].strip())
    st.subheader("Problem and objectives")
    st.markdown(
        "The project asks whether wines can be grouped from laboratory measurements alone. "
        "It compares candidate cluster counts, describes the groups, and assigns new samples to their nearest centroids."
    )
    st.subheader("Methodology and technologies")
    st.markdown(
        "Python, Pandas, and NumPy support data exploration. Scikit-learn provides StandardScaler, K-Means "
        "and PCA. Matplotlib and Seaborn generate reproducible figures. Plotly and Streamlit make the figures "
        "interactive. The Jupyter Notebook documents the workflow from loading through prediction."
    )
    st.subheader("Advantages and limitations")
    st.markdown(
        "The pipeline runs offline after dependencies are installed, needs no class labels, and yields inspectable centroids. "
        "The dataset covers one Italian region. K-Means favors compact groups, and two PCA axes omit some variation. "
        "The evaluation measures structure in the fitted sample and provides no estimate of quality or price."
    )
    st.subheader("Future scope")
    st.markdown(
        "Test cluster stability by resampling and compare against hierarchical clustering or Gaussian mixtures. "
        "Use independently collected samples to evaluate transfer to other regions."
    )
    st.subheader("Dataset attribution")
    st.markdown(
        "Aeberhard, S. & Forina, M. (1992). *Wine* [Dataset]. UCI Machine Learning Repository. "
        "[Dataset DOI](https://doi.org/10.24432/C5PC7J) and "
        "[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)."
    )


PAGES = {
    "Overview": overview,
    "Dataset Explorer": dataset_explorer,
    "Model Analysis": model_analysis,
    "Cluster Visualization": cluster_visualization,
    "Cluster Prediction": cluster_prediction,
    "About Project": about_project,
}


def main() -> None:
    st.set_page_config(page_title="WineCluster", layout="wide", initial_sidebar_state="auto")
    st.html(PROJECT_ROOT / "assets" / "dashboard.css")
    with st.sidebar:
        st.html('<div class="brand"><span class="brand-mark" aria-hidden="true">W</span><span class="brand-name">WineCluster</span></div>')
        st.caption("UCI Wine · Chemical profiles")
        st.divider()
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="page")
        st.divider()
        st.caption("Corizo Machine Learning Major Project")
    features = dataset()
    artifact_version = MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.is_file() else None
    analysis = dashboard_analysis(artifact_version)
    PAGES[page](features, analysis)


if __name__ == "__main__":
    main()
