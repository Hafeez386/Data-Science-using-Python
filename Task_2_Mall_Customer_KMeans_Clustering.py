"""K-Means customer segmentation using annual income and spending score."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


DATA_FILE = Path(__file__).with_name("Mall_Customers.csv")
OUTPUT_DIR = Path(__file__).parent
FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]
K = 5  # The elbow curve begins to level off around 5 clusters.


def main():
    customers = pd.read_csv(DATA_FILE)
    customers = customers.rename(
        columns={
            "Annual_Income_(k$)": "Annual Income (k$)",
            "Spending_Score": "Spending Score (1-100)",
        }
    )

    print("Dataset shape:", customers.shape)
    print("\nData types:\n", customers.dtypes)
    print("\nMissing values:\n", customers.isnull().sum())
    print("\nSummary statistics:\n", customers.describe(include="all"))

    # Genre is categorical, but the requested clustering uses only the two
    # numeric columns below, so genre is not encoded or used as a feature.
    selected_features = customers[FEATURES]
    imputed_features = SimpleImputer(strategy="median").fit_transform(selected_features)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(imputed_features)

    # EDA: check numeric relationships and the category distribution.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    correlation = customers.select_dtypes(include="number").corr()
    image = axes[0].imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_title("Numeric Feature Correlations")
    axes[0].set_xticks(range(len(correlation.columns)))
    axes[0].set_xticklabels(correlation.columns, rotation=90, fontsize=8)
    axes[0].set_yticks(range(len(correlation.columns)))
    axes[0].set_yticklabels(correlation.columns, fontsize=8)
    fig.colorbar(image, ax=axes[0], fraction=0.046)

    axes[1].scatter(
        customers[FEATURES[0]], customers[FEATURES[1]], alpha=0.7, color="teal"
    )
    axes[1].set_title("Income vs Spending Score")
    axes[1].set_xlabel(FEATURES[0])
    axes[1].set_ylabel(FEATURES[1])

    customers["Genre"].value_counts().plot(kind="bar", ax=axes[2], color="slateblue")
    axes[2].set_title("Customer Count by Genre")
    axes[2].set_xlabel("Genre")
    axes[2].set_ylabel("Number of customers")
    axes[2].tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mall_customers_eda.png", dpi=150)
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
    plt.title("Mall Customers Elbow Method")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mall_customers_elbow.png", dpi=150)
    plt.show()

    # Fit K-Means and add the cluster number to the original customer data.
    kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_features)
    results = customers.copy()
    results["Cluster"] = labels
    print(f"\nChosen k: {K}")
    print("\nCustomers with their cluster labels:\n", results.to_string(index=False))

    # Convert centroid coordinates back to income and spending score units.
    centroids = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_), columns=FEATURES
    )
    print("\nCluster centroids:\n", centroids.round(2))
    income_midpoint = customers[FEATURES[0]].median()
    spending_midpoint = customers[FEATURES[1]].median()
    print("\nCluster interpretations:")
    for cluster, center in centroids.iterrows():
        income = "higher-income" if center[FEATURES[0]] >= income_midpoint else "lower-income"
        spending = (
            "higher-spending"
            if center[FEATURES[1]] >= spending_midpoint
            else "lower-spending"
        )
        print(f"  Cluster {cluster}: {income}, {spending} customers.")
    print(
        "These segments can help businesses tailor offers; cluster numbers are "
        "labels, not rankings."
    )

    # Plot customer clusters and mark each centroid.
    colors = ["red", "blue", "green", "purple", "orange"]
    plt.figure(figsize=(8, 6))
    for cluster in range(K):
        points = labels == cluster
        plt.scatter(
            customers.loc[points, FEATURES[0]],
            customers.loc[points, FEATURES[1]],
            color=colors[cluster],
            label=f"Cluster {cluster}",
            alpha=0.7,
        )
    plt.scatter(
        centroids[FEATURES[0]],
        centroids[FEATURES[1]],
        marker="X",
        s=250,
        color="black",
        label="Centroids",
    )
    plt.title("Customer Segments by Income and Spending")
    plt.xlabel(FEATURES[0])
    plt.ylabel(FEATURES[1])
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mall_customers_clusters.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
