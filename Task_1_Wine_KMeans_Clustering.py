
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


DATA_FILE = Path(__file__).with_name("wine-clustering.csv")
OUTPUT_DIR = Path(__file__).parent
K = 3  # The elbow curve begins to level off around 3 clusters.


def main():
    wines = pd.read_csv(DATA_FILE)

    print("Dataset shape:", wines.shape)
    print("\nData types:\n", wines.dtypes)
    print("\nMissing values:\n", wines.isnull().sum())
    print("\nSummary statistics:\n", wines.describe().round(2))

    # This dataset contains only numeric features, so no categorical encoding is needed.
    features = wines.select_dtypes(include="number")
    imputer = SimpleImputer(strategy="median")
    imputed_features = imputer.fit_transform(features)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(imputed_features)

    # EDA: correlation heatmap and feature distributions after scaling.
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    correlation = features.corr()
    image = axes[0].imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_title("Wine Feature Correlations")
    axes[0].set_xticks(range(len(features.columns)))
    axes[0].set_xticklabels(features.columns, rotation=90, fontsize=8)
    axes[0].set_yticks(range(len(features.columns)))
    axes[0].set_yticklabels(features.columns, fontsize=8)
    fig.colorbar(image, ax=axes[0], fraction=0.046)

    axes[1].boxplot(scaled_features, tick_labels=features.columns)
    axes[1].set_title("Scaled Feature Distributions")
    axes[1].tick_params(axis="x", labelrotation=90, labelsize=8)
    axes[1].set_ylabel("Standardized value")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "wine_eda.png", dpi=150)
    plt.show()

    # Elbow method: compare within-cluster sum of squares for k=1..10.
    k_values = range(1, 11)
    wcss = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(scaled_features)
        wcss.append(model.inertia_)

    plt.figure(figsize=(7, 5))
    plt.plot(list(k_values), wcss, marker="o")
    plt.title("Wine Elbow Method")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wine_elbow.png", dpi=150)
    plt.show()

    # Fit the selected model and print one label for every sample.
    kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_features)
    results = wines.copy()
    results["Cluster"] = labels
    print(f"\nChosen k: {K}")
    print("\nCluster labels for every wine sample:\n", results.to_string(index=False))

    # Centroids are converted back to the original chemical measurement units.
    centroids = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=features.columns,
    )
    print("\nCluster centroids (original feature units):\n", centroids.round(2))
    print(
        "\nSummary of findings:\n"
        "The 178 wine samples were grouped into 3 clusters using their 13 scaled "
        "chemical features. Cluster 0 has lower average alcohol, color intensity, "
        "and proline than the other groups. Cluster 1 has the highest average "
        "malic acid and color intensity, while Cluster 2 has the highest average "
        "alcohol, phenols/flavanoids, and proline. These differences show that "
        "the clusters represent wines with distinct chemical profiles; cluster "
        "numbers are labels, not rankings."
    )

    # PCA gives a two-dimensional view of the 13-dimensional scaled dataset.
    pca = PCA(n_components=2)
    principal_components = pca.fit_transform(scaled_features)
    plt.figure(figsize=(8, 6))
    for cluster in range(K):
        points = labels == cluster
        plt.scatter(
            principal_components[points, 0],
            principal_components[points, 1],
            label=f"Cluster {cluster}",
            alpha=0.75,
        )
    plt.title("Wine Clusters (First Two Principal Components)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wine_clusters_pca.png", dpi=150)
    plt.show()
    print(
        "\nPCA variance explained by the first two components:",
        f"{pca.explained_variance_ratio_.sum():.1%}",
    )


if __name__ == "__main__":
    main()
