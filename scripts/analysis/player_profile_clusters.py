import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings("ignore")


# -------------------------------------------------------------------------
# Config
# -------------------------------------------------------------------------
DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_raw.parquet"

CLUSTERING_FEATURES = [
    "villain_VPIP",
    "villain_PFR",
    "villain_AF",
    "villain_limp_pct",
    "villain_3bet_pct",
    "villain_fold_to_cbet_flop_pct",
    "villain_cbet_flop_pct"
]

# DBSCAN hyperparameters — tune these based on the k-distance plot
EPS         = 1.5   # starting point — adjust after viewing k-distance plot
MIN_SAMPLES = 50    # minimum cluster size


# -------------------------------------------------------------------------
# Load & deduplicate to one row per villain
# -------------------------------------------------------------------------
def load_data(path):
    print("Loading dataset...")
    df = pd.read_parquet(path)
    df = df[df["villain_total_hands"] >= 50].copy()

    # One row per unique villain
    df = df.drop_duplicates(subset="villain_id")[
        ["villain_id"] + CLUSTERING_FEATURES
    ].copy()

    print(f"  Unique villains: {len(df)}")

    # Drop any nulls in clustering features
    before = len(df)
    df = df.dropna(subset=CLUSTERING_FEATURES)
    after = len(df)
    if before != after:
        print(f"  Dropped {before - after} rows with nulls in clustering features")

    return df


# -------------------------------------------------------------------------
# K-Distance Plot
# Helps identify a good eps value — look for the "elbow" in the curve
# -------------------------------------------------------------------------
def plot_k_distance(X_scaled, k=5):
    print("\nComputing k-distance plot...")
    nbrs = NearestNeighbors(n_neighbors=k).fit(X_scaled)
    distances, _ = nbrs.kneighbors(X_scaled)
    distances = np.sort(distances[:, k-1], axis=0)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(distances, color="steelblue", linewidth=1.2)
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel(f"{k}-NN Distance")
    ax.set_title(f"K-Distance Plot (k={k}) — Look for the elbow to choose eps")
    ax.axhline(EPS, color="tomato", linestyle="--", linewidth=1.2, label=f"Current eps={EPS}")
    ax.legend()
    plt.tight_layout()
    plt.savefig("k_distance_plot.png", dpi=150)
    plt.show()
    print("  Saved: k_distance_plot.png")


# -------------------------------------------------------------------------
# Run DBSCAN
# -------------------------------------------------------------------------
def run_dbscan(X_scaled, eps, min_samples):
    print(f"\nRunning DBSCAN (eps={eps}, min_samples={min_samples})...")
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(X_scaled)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    n_total    = len(labels)

    print(f"  Clusters found : {n_clusters}")
    print(f"  Noise points   : {n_noise} ({100 * n_noise / n_total:.1f}%)")
    print(f"\n  Cluster sizes:")
    for label in sorted(set(labels)):
        count = (labels == label).sum()
        name  = "Noise" if label == -1 else f"Cluster {label}"
        print(f"    {name}: {count:,} ({100 * count / n_total:.1f}%)")

    return labels


# -------------------------------------------------------------------------
# Visualise clusters using PCA (reduce to 2D for plotting)
# -------------------------------------------------------------------------
def plot_clusters_pca(X_scaled, labels, feature_names):
    print("\nReducing to 2D with PCA for visualisation...")
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_scaled)

    var_explained = pca.explained_variance_ratio_
    print(f"  Variance explained: PC1={var_explained[0]:.1%}, PC2={var_explained[1]:.1%}, Total={sum(var_explained):.1%}")

    unique_labels = sorted(set(labels))
    n_clusters    = len(unique_labels) - (1 if -1 in unique_labels else 0)
    colors        = cm.tab10(np.linspace(0, 1, max(n_clusters, 1)))

    fig, ax = plt.subplots(figsize=(10, 7))

    color_idx = 0
    for label in unique_labels:
        mask  = labels == label
        name  = "Noise" if label == -1 else f"Cluster {label}"
        color = "lightgray" if label == -1 else colors[color_idx]
        alpha = 0.15 if label == -1 else 0.5
        size  = 5 if label == -1 else 10

        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=[color], alpha=alpha, s=size, label=name, rasterized=True)

        if label != -1:
            # Label centroid
            cx, cy = X_2d[mask, 0].mean(), X_2d[mask, 1].mean()
            ax.annotate(f"C{label}", (cx, cy),
                        fontsize=11, fontweight="bold", ha="center",
                        color=color, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6))
            color_idx += 1

    ax.set_xlabel(f"PC1 ({var_explained[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1%} variance)")
    ax.set_title(f"DBSCAN Clusters (eps={EPS}, min_samples={MIN_SAMPLES})")
    ax.legend(loc="upper right", fontsize=9, markerscale=2)
    plt.tight_layout()
    plt.savefig("dbscan_clusters_pca.png", dpi=150)
    plt.show()
    print("  Saved: dbscan_clusters_pca.png")


# -------------------------------------------------------------------------
# Visualise clusters on VPIP vs PFR axes (most interpretable)
# -------------------------------------------------------------------------
def plot_clusters_vpip_pfr(df, labels):
    unique_labels = sorted(set(labels))
    n_clusters    = len(unique_labels) - (1 if -1 in unique_labels else 0)
    colors        = cm.tab10(np.linspace(0, 1, max(n_clusters, 1)))

    fig, ax = plt.subplots(figsize=(10, 7))

    color_idx = 0
    for label in unique_labels:
        mask  = labels == label
        name  = "Noise" if label == -1 else f"Cluster {label}"
        color = "lightgray" if label == -1 else colors[color_idx]
        alpha = 0.15 if label == -1 else 0.4
        size  = 5 if label == -1 else 10

        ax.scatter(
            df["villain_VPIP"].values[mask].clip(0, 90),
            df["villain_PFR"].values[mask].clip(0, 50),
            c=[color], alpha=alpha, s=size, label=name, rasterized=True
        )

        if label != -1:
            color_idx += 1

    ax.set_xlabel("Villain VPIP (%)")
    ax.set_ylabel("Villain PFR (%)")
    ax.set_title(f"DBSCAN Clusters on VPIP vs PFR (eps={EPS}, min_samples={MIN_SAMPLES})")
    ax.legend(loc="upper left", fontsize=9, markerscale=2)
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 50)
    plt.tight_layout()
    plt.savefig("dbscan_clusters_vpip_pfr.png", dpi=150)
    plt.show()
    print("  Saved: dbscan_clusters_vpip_pfr.png")


# -------------------------------------------------------------------------
# Profile summary — mean of each feature per cluster
# -------------------------------------------------------------------------
def summarise_clusters(df, labels):
    df = df.copy()
    df["cluster"] = labels
    df = df[df["cluster"] != -1]  # exclude noise

    summary = df.groupby("cluster")[CLUSTERING_FEATURES].mean().round(2)
    summary["n"] = df.groupby("cluster").size()

    print("\nCluster Feature Means:")
    print(summary.to_string())

    return summary


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def main():
    df = load_data(DATASET_PATH)

    # Scale features — essential for DBSCAN
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(df[CLUSTERING_FEATURES])

    # Step 1 — k-distance plot to validate eps choice
    plot_k_distance(X_scaled, k=5)

    # Step 2 — run DBSCAN
    labels = run_dbscan(X_scaled, eps=EPS, min_samples=MIN_SAMPLES)
    df["cluster"] = labels

    # Step 3 — visualise
    plot_clusters_pca(X_scaled, labels, CLUSTERING_FEATURES)
    plot_clusters_vpip_pfr(df, labels)

    # Step 4 — summarise cluster characteristics
    summarise_clusters(df, labels)

    # Step 5 — save villain_id -> cluster mapping for use in modelling
    mapping = df[["villain_id", "cluster"]].copy()
    mapping.to_parquet("villain_cluster_mapping.parquet", index=False)
    print("\nSaved villain -> cluster mapping to: villain_cluster_mapping.parquet")


if __name__ == "__main__":
    main()