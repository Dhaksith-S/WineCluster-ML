# WineCluster Project Abstract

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
