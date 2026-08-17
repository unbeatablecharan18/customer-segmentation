from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score


def plot_elbow_curve(metrics: pd.DataFrame, output_path: str = "outputs/figures/elbow_plot.png") -> None:
    """
    Plot the elbow curve (inertia vs K) to visualize the elbow method for K selection.
    
    Args:
        metrics: DataFrame from evaluate_kmeans() containing 'k' and 'inertia' columns
        output_path: Path to save the elbow plot
    """
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    plt.plot(metrics["k"], metrics["inertia"], marker="o", linestyle="-", linewidth=2, markersize=8, color="#0072B2")
    plt.xlabel("Number of Clusters (K)", fontsize=12)
    plt.ylabel("Inertia (Within-cluster sum of squares)", fontsize=12)
    plt.title("Elbow Method for Optimal K Selection", fontsize=14, fontweight="bold")
    plt.xticks(metrics["k"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_kmeans(
    X: np.ndarray,
    k_values: List[int],
    random_state: int = 42,
    n_init: int = 10,
) -> pd.DataFrame:
    records = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X)
        inertia = model.inertia_
        silhouette = silhouette_score(X, labels) if k > 1 else float("nan")
        dbi = davies_bouldin_score(X, labels) if k > 1 else float("nan")
        records.append({"k": k, "inertia": inertia, "silhouette": silhouette, "davies_bouldin": dbi})
    return pd.DataFrame(records)


def train_kmeans(
    X: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
    n_init: int = 10,
) -> Tuple[KMeans, np.ndarray]:
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    labels = model.fit_predict(X)
    return model, labels


def add_cluster_labels(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    df_with_labels = df.copy()
    df_with_labels["Cluster"] = labels
    return df_with_labels


def cluster_centers_df(model: KMeans, feature_names: List[str]) -> pd.DataFrame:
    return pd.DataFrame(model.cluster_centers_, columns=feature_names)
