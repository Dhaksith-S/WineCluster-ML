"""Publication figures for the notebook and interactive figures for the dashboard."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from matplotlib.ticker import MaxNLocator

from src.clustering import Analysis
from src.data_loader import FEATURES

CLUSTER_COLORS = ["#f18ba4", "#edba76", "#8ed0c4", "#bc9be8", "#9cb9f0"]
PRINT_COLORS = ["#9b3458", "#976016", "#17776d", "#6a4893", "#4666a2"]
PLOT_TEXT = "#d8c7cd"
PLOT_MUTED = "#bda9b1"
PLOT_GRID = "#44303a"


def cluster_color(cluster: int, palette: list[str] = CLUSTER_COLORS) -> str:
    return palette[cluster % len(palette)]


def component_labels(analysis: Analysis) -> tuple[str, str]:
    first, second = analysis.metrics["pca_explained_variance"]
    return f"PC1 ({first:.1%})", f"PC2 ({second:.1%})"


def distribution_figure(features: pd.DataFrame):
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(4, 4, figsize=(12, 8), layout="constrained")
        fig.suptitle("Distributions of wine measurements", fontsize=16)
        for name, ax in zip(features.columns, axes.flat):
            sns.histplot(features[name], bins=15, color="#9b3458", ax=ax)
            ax.set(title=FEATURES[name][0], xlabel="", ylabel="Count")
        for ax in list(axes.flat)[features.shape[1]:]:
            ax.set_axis_off()
    return fig


def correlation_figure(features: pd.DataFrame):
    names = [FEATURES[name][0] for name in features.columns]
    correlation = features.corr().set_axis(names).set_axis(names, axis=1)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    sns.heatmap(
        correlation, ax=ax, cmap="vlag", center=0, vmin=-1, vmax=1,
        square=True, annot=True, fmt=".2f", annot_kws={"size": 6},
        cbar_kws={"label": "Pearson r", "shrink": 0.76},
    )
    ax.set_title("Correlation between chemical measurements")
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    return fig


def selection_figure(analysis: Analysis):
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        for ax, column, title, color in zip(
            axes, ["inertia", "silhouette"], ["Elbow method", "Silhouette analysis"],
            ["#9b3458", "#17776d"],
        ):
            values = analysis.candidates[column].dropna()
            ax.plot(values.index, values, "-o", color=color, markersize=5)
            ax.axvline(analysis.metrics["clusters"], color="#765664", alpha=0.7, linestyle="--")
            ax.set(title=title, xlabel="Number of clusters (K)", ylabel=column.capitalize())
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def cluster_figure(analysis: Analysis):
    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        for cluster, samples in analysis.projection.groupby("cluster"):
            ax.scatter(
                samples["PC1"], samples["PC2"], label=f"Cluster {cluster}",
                color=cluster_color(cluster, PRINT_COLORS), alpha=0.82, s=24,
            )
        first, second = component_labels(analysis)
        ax.set(title="Wine clusters in two principal components", xlabel=first, ylabel=second)
        ax.legend(frameon=False)
    return fig


def style_plot(fig: go.Figure, height: int = 345) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height,
        font={"family": "Segoe UI, Arial, sans-serif", "size": 12, "color": PLOT_TEXT},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 12, "r": 15, "t": 24, "b": 14},
        hoverlabel={"bgcolor": "#34202c", "font_color": "#fff3f4"},
        legend={"orientation": "h", "y": 1.02, "x": 0.02, "yanchor": "bottom"},
    )
    fig.update_xaxes(gridcolor=PLOT_GRID, zerolinecolor=PLOT_GRID, automargin=True)
    fig.update_yaxes(gridcolor=PLOT_GRID, zerolinecolor=PLOT_GRID, automargin=True)
    return fig


def interactive_pca(analysis: Analysis, height: int = 400) -> go.Figure:
    fig = go.Figure()
    for cluster, samples in analysis.projection.groupby("cluster"):
        fig.add_scatter(
            x=samples["PC1"], y=samples["PC2"], mode="markers", name=f"Cluster {cluster}",
            customdata=samples.index + 1,
            marker={
                "color": cluster_color(cluster), "opacity": 0.86, "size": 8,
                "line": {"width": 0.55, "color": "#20141c"},
            },
            hovertemplate="Sample %{customdata}<br>PC1 %{x:.2f}<br>PC2 %{y:.2f}<extra>%{fullData.name}</extra>",
        )
    first, second = component_labels(analysis)
    fig.update_layout(xaxis_title=first, yaxis_title=second)
    return style_plot(fig, height)


def interactive_distribution(features: pd.DataFrame, name: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=features[name], nbinsx=18, marker_color="#df7895"))
    fig.update_layout(xaxis_title=FEATURES[name][0], yaxis_title="Samples", bargap=0.07)
    return style_plot(fig)


def interactive_correlation(features: pd.DataFrame) -> go.Figure:
    names = [FEATURES[name][0] for name in features.columns]
    fig = go.Figure(go.Heatmap(
        x=names, y=names, z=features.corr().to_numpy(), zmin=-1, zmax=1,
        colorscale=["#6cc4b4", "#2e222c", "#e788a0"], colorbar={"title": "Pearson r"},
        hovertemplate="%{y} / %{x}<br>Pearson r %{z:.2f}<extra></extra>",
    ))
    fig.update_xaxes(tickangle=-40, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return style_plot(fig, 485)


def interactive_selection(analysis: Analysis, measure: str) -> go.Figure:
    values = analysis.candidates[measure].dropna()
    fig = go.Figure(go.Scatter(
        x=values.index, y=values, mode="lines+markers", line={"color": "#ee8fa7", "width": 2.5},
        marker={"size": 7}, hovertemplate="K %{x}<br>Value %{y:.4f}<extra></extra>",
    ))
    fig.add_vline(x=analysis.metrics["clusters"], line_color="#edba76", line_dash="dash")
    fig.update_layout(xaxis_title="Number of clusters (K)", yaxis_title=measure.capitalize())
    fig.update_xaxes(dtick=1)
    return style_plot(fig, 305)


def interactive_counts(analysis: Analysis) -> go.Figure:
    counts = analysis.metrics["cluster_counts"]
    labels = [f"Cluster {cluster}" for cluster in range(len(counts))]
    fig = go.Figure(go.Bar(
        x=labels, y=counts, marker_color=[cluster_color(cluster) for cluster in range(len(counts))],
        text=counts, textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>%{y} samples<extra></extra>",
    ))
    fig.update_layout(yaxis_title="Samples", bargap=0.44)
    fig.update_yaxes(range=[0, max(counts) * 1.22])
    return style_plot(fig, 270)


def interactive_centers(analysis: Analysis) -> go.Figure:
    centers = analysis.standardized_centers
    names = [FEATURES[name][0] for name in centers.columns]
    limit = float(np.abs(centers.to_numpy()).max())
    fig = go.Figure(go.Heatmap(
        x=[f"Cluster {cluster}" for cluster in centers.index], y=names, z=centers.to_numpy().T,
        zmin=-limit, zmax=limit, colorscale=["#77c8b9", "#2e222c", "#ed8da5"],
        colorbar={"title": "z-score"},
        hovertemplate="%{x}<br>%{y}: %{z:+.2f} SD<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return style_plot(fig, 440)
