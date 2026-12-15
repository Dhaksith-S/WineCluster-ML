# WineCluster Project Report

## 1. Abstract

Wine samples can differ in chemical composition, and several of those differences may occur
together. WineCluster investigates whether laboratory measurements alone reveal groups of
chemically similar wines. The project uses the UCI Wine dataset bundled with scikit-learn.
It contains 178 samples from one Italian region and 13 numerical features, including alcohol,
malic acid, flavonoids, color intensity, and proline. The original cultivar labels are excluded
throughout the analysis.

The workflow audits missing values and duplicates, explores feature distributions and
correlations, and standardizes the measurements using StandardScaler. K-Means groups the
standardized samples by minimizing their squared distances to cluster centroids. The elbow
curve tracks inertia for K from 1 to 10, while the mean silhouette selects among K from 2
to 10. The final model is assessed using the silhouette score, Davies–Bouldin index, and
Calinski–Harabasz score. Principal component analysis (PCA) provides a two-dimensional view
of the fitted groups.

The highest silhouette score selected 3 clusters, containing 65, 51,
and 62 samples in cluster ID order. The silhouette score was 0.2849, the
Davies–Bouldin index was 1.3892, the Calinski–Harabasz score was 70.94, and inertia was
1277.93. The two displayed principal components explained 55.41% of standardized
variance. Differences in centroid profiles support interpretation of the groups within this
dataset. A saved preprocessing and clustering pipeline assigns new measurements to their
closest centroid through a Streamlit dashboard. The cluster IDs summarize chemical similarity
and cannot establish wine quality, price, or confirmed wine categories.

**Keywords** · Unsupervised learning, K-Means, wine chemistry, feature standardization, silhouette score, PCA

## 2. Introduction

Chemical analysis describes wine through measurable properties such as organic acids, phenolic compounds, and
color. Unsupervised learning can explore these measurements without requiring category labels. WineCluster uses
this approach to create groups and summarize differences that are visible in their chemical profiles.

## 3. Problem statement

Given a matrix of laboratory measurements, discover groups of similar wines and explain how those groups differ.
The solution must choose a cluster count from the feature data and reuse the same transformation for new samples.

## 4. Project objectives

- Audit and explore the 13 input features.
- Compare candidate K values with inertia and average silhouette.
- Fit a reproducible, label-free model and interpret its centroids.
- Show the groups in a two-dimensional PCA projection and provide interactive prediction.

## 5. Existing approach

The Wine dataset is commonly supplied as a classification benchmark, where a supervised model learns from examples
with cultivar labels. Exploratory grouping can use hierarchical clustering to reveal nested structure, or DBSCAN
to find dense regions and identify noise. This project uses K-Means because its centroids provide a direct summary
of the measurements in each group. [Scikit-learn clustering guide](https://scikit-learn.org/1.7/modules/clustering.html)

## 6. Proposed approach

Audit the measurements, standardize each feature, and compare ten candidate K-Means fits. Select K with average
silhouette over the admissible range, then refit the pipeline on all 178 observations. Use PCA and standardized
centroids to inspect the result. A Streamlit dashboard exposes the data and provides a validated prediction form.

## 7. Dataset description

The built-in scikit-learn copy of UCI Wine contains 178 observations of wines from the same Italian region. There
are 13 numerical measurements: alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, flavonoids,
nonflavonoid phenols, proanthocyanins, color intensity, hue, OD280/OD315 of diluted wine, and proline.
The loader reads only the feature table. [Scikit-learn Wine loader](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_wine.html)

The audit found 0 missing values and 0 duplicate rows.
Every feature was retained, and no imputation or row removal was required.

## 8. Technology stack

| Tool | Use |
| --- | --- |
| Python, NumPy, Pandas | Data validation, statistics, and analysis |
| Scikit-learn | StandardScaler, K-Means, PCA, and evaluation |
| Matplotlib, Seaborn | Reproducible analytical figures |
| Plotly, Streamlit | Interactive dashboard and prediction form |
| Jupyter Notebook | Executed walkthrough of the analysis |
| Joblib, pytest, GitHub Actions | Model persistence, tests, and continuous integration |

## 9. System architecture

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

The training script writes the metrics and figures and saves the fitted preprocessing and clustering pipeline
with the analysis data. The dashboard loads this artifact. New inputs pass model validation, then the saved
scaler transforms the measurements and the saved K-Means estimator assigns a centroid.

## 10. Machine learning methodology

StandardScaler subtracts each feature mean and divides by its training population standard deviation. This gives
features comparable units for Euclidean distance. K-Means uses seed 42 and 30 initializations per candidate to
reduce sensitivity to starting centroids. Inertia is evaluated for K = 1–10. Silhouette is evaluated for K = 2–10,
with the smallest K selected in case of a tie. The final metrics use the same standardized 13-dimensional data.

## 11. Algorithm explanation

K-Means alternates between assigning each sample to its nearest centroid and recomputing each centroid as the mean
of assigned samples. It seeks to minimize the total squared distance between samples and their assigned centers.
Multiple initializations reduce the chance of a poor local solution. PCA creates orthogonal directions ordered by
explained variance. Projection onto the first two directions makes the groups easier to inspect. The fitted model
uses the full feature space for assignments. [K-Means API](https://scikit-learn.org/1.7/modules/generated/sklearn.cluster.KMeans.html) · [PCA API](https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.PCA.html)

## 12. Implementation

The `src` package loads feature-only data, validates inputs, trains the estimators, and builds figures shared by
the notebook and dashboard. `train_model.py` writes the Joblib model and machine-readable outputs.
The dashboard requires all 13 finite measurements, individually bounded by the observed minima and maxima.
For a demonstration, the vector of feature medians is assigned to cluster 0.

## 13. Exploratory data analysis

The distributions and descriptive statistics show differences in range and shape. Proline values range from
278 to 1680, while hue runs from 0.48
to 1.71. This scale difference motivates standardization. The strongest absolute pairwise
Pearson relationship is between total phenols and flavonoids (r = 0.86). Standardization preserves correlations,
so some related measurements may still contribute overlapping information to the fitted distance.

![Histograms of all thirteen chemical measurements](assets/figures/feature_distributions.png)

![Pearson correlation heatmap](assets/figures/feature_correlations.png)

## 14. Evaluation metrics

| Metric | Meaning |
| --- | --- |
| Silhouette score | Compares the distance to samples in the assigned cluster with the nearest other cluster. Higher is better. |
| Davies–Bouldin index | Compares cluster spread to centroid separation. Lower is better. |
| Calinski–Harabasz score | Compares between-cluster dispersion with within-cluster dispersion. Higher is better. |
| Inertia | Sums squared distances to assigned centroids. It generally decreases as K increases. |
| PCA explained variance | The percentage of standardized variance retained by each displayed component. |

These are internal evaluation criteria. The clustering scores summarize the fitted sample and the PCA variance
quantifies the retained information in the projection. [Clustering performance evaluation](https://scikit-learn.org/1.7/modules/clustering.html#clustering-performance-evaluation)

## 15. Results and discussion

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

K = 3 has the best silhouette of the tested values, ahead of K = 2 (0.2593).
Inertia falls by 23.0% from K = 2 to 3 and by 8.0% from K = 3 to 4.
The elbow curve provides context for the silhouette-based choice.

![Elbow and silhouette curves with the chosen K marked](assets/figures/cluster_selection.png)

| Cluster | Samples | Largest centroid deviations |
| --- | ---: | --- |
| 0 | 65 | Higher hue and od280/od315 and lower alcohol and color intensity relative to the dataset average. |
| 1 | 51 | Higher color intensity and malic acid and lower od280/od315 and flavonoids relative to the dataset average. |
| 2 | 62 | Higher proline and flavonoids and lower alcalinity of ash and nonflavonoid phenols relative to the dataset average. |

The descriptions compare each group centroid with the dataset average in standardized units. The first
two principal components show 55.41% of total variance, so visible overlap can coexist with additional
separation in the fitted space. The cluster IDs identify fitted groups and are arbitrary.

![Two-component PCA scatter plot colored by cluster](assets/figures/pca_clusters.png)

## 16. Advantages

The bundled dataset needs no additional download. The complete feature-only workflow is reproducible with a
fixed seed and pinned dependencies. Reporting both original-scale and standardized centroids makes it practical
to inspect raw measurements and compare changes across features.

## 17. Limitations

The sample is small and drawn from one region. K-Means favors compact groups in Euclidean space and can be
sensitive to outliers, correlated features, and scaling choices. Clustering and internal evaluation use the same
data, so the results do not measure generalization. Individually in-range measurements can form an unusual
combination. Membership cannot establish wine quality, prices, or confirmed categories.

## 18. Future scope

Compare partitions under bootstrap resampling and alternative scaling. Explore models such as agglomerative
clustering and Gaussian mixtures. Test stability and applicability on independently measured wines from other
regions and investigate distances to the nearest centroid as a way to flag unusual profiles.

## 19. Conclusion

The feature-only workflow found 3 interpretable groups with an average silhouette of 0.2849. The two-dimensional
view and centroid comparisons explain complementary aspects of the selected partition. The saved model provides
a repeatable way to assign new wine profiles within the dashboard’s supported ranges.

## 20. References

1. Aeberhard, S. & Forina, M. (1992). *Wine* [Dataset]. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5PC7J) and [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
2. Scikit-learn. [Wine dataset loader](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_wine.html).
3. Scikit-learn. [StandardScaler](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.StandardScaler.html).
4. Scikit-learn. [K-Means and internal clustering metrics](https://scikit-learn.org/1.7/modules/clustering.html).
5. Scikit-learn. [Principal component analysis](https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.PCA.html).
6. Streamlit. [Plotly charts](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart).
