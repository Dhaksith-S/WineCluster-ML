# WineCluster

**Wine Clustering Using Unsupervised Machine Learning**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn 1.7.2](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit 1.50](https://img.shields.io/badge/Streamlit-1.50-BF4767?logo=streamlit&logoColor=white)
[![MIT license](https://img.shields.io/badge/License-MIT-80546B)](LICENSE)

WineCluster discovers groups of chemically similar samples in the UCI Wine dataset with K-Means. The dashboard
lets you trace how the cluster count was chosen, compare the groups, and assign a new set of measurements to its
nearest fitted centroid. This is a Corizo Machine Learning Major Project.

[Abstract](ABSTRACT.md) · [Project report](PROJECT_REPORT.md) ·
[Executed notebook](notebooks/wine_clustering.ipynb) · [Evaluation data](results/)

[Abstract PDF](docs/Project_Abstract.pdf) · [Abstract Word](docs/Project_Abstract.docx) ·
[Project report PDF](docs/Project_Report.pdf) · [Project report Word](docs/Project_Report.docx)

## Problem and objectives

Can wine samples be grouped from laboratory measurements alone? WineCluster audits and explores the data, compares
candidate cluster counts, interprets the fitted centroids, and reuses the trained pipeline for prediction.

## Dataset

The UCI Wine dataset has **178 samples**, **13 numerical chemical measurements**, **0 missing
entries**, and **0 duplicate profiles** in this run. The data come with scikit-learn
through `load_wine(as_frame=True).data`. The original cultivar labels are excluded from all preprocessing, model
selection, training, visualization, evaluation, and prediction.

## Architecture and workflow

```mermaid
flowchart LR
    A[UCI Wine measurements] --> B[Audit and explore]
    B --> C[StandardScaler]
    C --> D[Compare candidate K values]
    D --> E[Fit K-Means]
    C --> F[Fit PCA for display]
    E --> G[Model artifact and metrics]
    F --> G
    G --> H[Streamlit dashboard]
    I[New sample] --> H
    H --> J[Validate, scale, and predict]
```

1. Audit the data and explore distributions, descriptive statistics, and Pearson correlations.
2. Standardize all 13 features. Fit K-Means with seed 42 and 30 initializations per K.
3. Plot inertia for K = 1–10. Choose the highest average silhouette over K = 2–10.
4. Refit at the selected K. Evaluate clustering in 13 dimensions and fit a two-component PCA for visualization.
5. Export the fitted pipeline and results. Validate new measurements before assigning the nearest centroid.

## Evaluation

| Measure | Value |
| --- | ---: |
| Selected clusters | 3 |
| Silhouette score | 0.2849 |
| Davies–Bouldin index | 1.3892 |
| Calinski–Harabasz score | 70.94 |
| Inertia | 1277.93 |
| PCA explained variance, PC1 | 36.20% |
| PCA explained variance, PC2 | 19.21% |
| PCA explained variance, combined | 55.41% |

| Cluster | Samples | Largest centroid deviations |
| --- | ---: | --- |
| 0 | 65 | Higher hue and od280/od315 and lower alcohol and color intensity relative to the dataset average. |
| 1 | 51 | Higher color intensity and malic acid and lower od280/od315 and flavonoids relative to the dataset average. |
| 2 | 62 | Higher proline and flavonoids and lower alcalinity of ash and nonflavonoid phenols relative to the dataset average. |

The scores measure structure on the fitted data. K = 3 had the highest tested silhouette. The next highest was
K = 2 (0.2593). PCA explains how much variation the picture retains.
It does not change how the model fits or predicts. [Full candidate scores](results/candidate_scores.csv)

## Generated figures

![Inertia and silhouette curves with the selected K marked](assets/figures/cluster_selection.png)

![PCA scatter plot showing the fitted groups](assets/figures/pca_clusters.png)

[Feature distributions](assets/figures/feature_distributions.png) ·
[Pearson correlation heatmap](assets/figures/feature_correlations.png)

## Interactive dashboard

| Section | What you can do |
| --- | --- |
| Overview | See the sample and feature counts, selected K, silhouette score, workflow, and cluster map. |
| Dataset Explorer | Sort the dataset, read feature definitions, inspect the audit, and switch histogram features. |
| Model Analysis | Compare inertia and silhouette curves and inspect the final metrics and PCA variance. |
| Cluster Visualization | Hover over PCA points, filter clusters with the legend, and compare centroid profiles. |
| Cluster Prediction | Enter 13 measurements and see the cluster and its chemical profile. |
| About Project | Read the abstract, methodology, limitations, and dataset attribution. |

![WineCluster running in the browser](assets/screenshots/overview.png)

| Dataset Explorer | Model Analysis |
| --- | --- |
| ![Dataset Explorer](assets/screenshots/dataset-explorer.png) | ![Model Analysis](assets/screenshots/model-analysis.png) |
| **Cluster Visualization** | **Cluster Prediction** |
| ![Cluster Visualization](assets/screenshots/cluster-visualization.png) | ![Cluster Prediction](assets/screenshots/cluster-prediction.png) |

## Technology stack

Python 3.11, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter Notebook, Joblib, and pytest.

## Repository layout

```text
app.py                     Streamlit entry point
train_model.py             Train and export artifacts
src/                       Dataset, preprocessing, clustering, figures
notebooks/                 Executed walkthrough
models/                    Fitted scaler, K-Means, and analysis artifact
results/                   Metrics, K sweep, centroids, and PCA assignments
assets/                    Dashboard styling, figures, and screenshots
docs/                      Abstract and report in submission-friendly formats
tests/                     Pipeline, app, and notebook tests
.streamlit/config.toml     Dashboard theme
.github/workflows/         GitHub Actions checks
```

## Install and run

Use Python 3.11 from the repository root.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For PowerShell sessions that block activation, use `.\.venv\Scripts\python.exe` in place of `python`.

**macOS and Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Train, verify, and launch**

```bash
python train_model.py
python -m pytest -v
python -m streamlit run app.py
```

Open the local URL shown by Streamlit. Training regenerates the model, JSON/CSV results, and static PNG figures. Use the pinned
scikit-learn version to load the checked-in Joblib artifact, or retrain after a version change. Open the notebook from a session
started with `jupyter notebook` in the same environment. GitHub Actions trains and tests on Ubuntu and Windows.

## Limitations and future scope

The samples come from one region, and K-Means favors groups that are compact in Euclidean distance. The dashboard
accepts new values within the observed range of each feature. A valid set of in-range values may still be unusual
when considered as a complete profile. Cluster IDs describe chemical similarity and cannot establish quality,
price, or confirmed wine categories. Future work could test stability through resampling, compare hierarchical
clustering and Gaussian mixtures, and evaluate whether the profiles transfer to data from other regions.

## Attribution and license

Aeberhard, S. & Forina, M. (1992). *Wine* [Dataset]. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5PC7J) and [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The original project code is available under the [MIT License](LICENSE).
Dataset-derived figures and tables use the UCI measurements and preserve their attribution. [Scikit-learn Wine loader](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_wine.html)
