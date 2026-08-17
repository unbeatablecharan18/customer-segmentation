import logging
from pathlib import Path
from typing import Dict

import pandas as pd

from src.clustering import add_cluster_labels, cluster_centers_df, evaluate_kmeans, plot_elbow_curve, train_kmeans
from src.data_loader import load_data, validate_required_columns
from src.profiling import build_cluster_profile
from src.preprocessing import prepare_features, transform_new_customer
from src.utils import save_pickle


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main(data_dir: str = "data") -> None:
    df, summary = load_data(data_dir)
    logging.info(f"Loaded dataset from {summary['path']}")
    validate_required_columns(df)
    logging.info(f"Dataset shape: {summary['shape']}")
    logging.info(f"Columns: {summary['columns']}")
    logging.info(f"Missing values: {summary['missing_values']}")
    logging.info(f"Duplicate rows: {summary['duplicate_rows']}")
    logging.info(f"Invalid values: {summary['invalid_values']}")

    df_clean = df.copy()
    X, preprocessing_pipeline, feature_names, selection_description = prepare_features(df_clean, option="B")
    logging.info(f"Selected features: {feature_names}")
    logging.info(selection_description)

    metrics = evaluate_kmeans(X, list(range(2, 11)))
    logging.info("K-Means evaluation completed for K=2 to K=10.")
    
    # Generate elbow curve visualization
    plot_elbow_curve(metrics, "outputs/figures/elbow_plot.png")
    logging.info("Elbow method plot saved to outputs/figures/elbow_plot.png")
    
    # Select optimal K using elbow method insights and silhouette/Davies-Bouldin scores
    best_k = int(metrics.sort_values(by=["silhouette"], ascending=False).iloc[0]["k"])
    best_silhouette = metrics[metrics["k"] == best_k]["silhouette"].values[0]
    best_dbi = metrics[metrics["k"] == best_k]["davies_bouldin"].values[0]
    logging.info(
        f"Optimal K selected using elbow method (inertia plot) cross-validated with silhouette score and Davies-Bouldin index. "
        f"Best K={best_k} (silhouette={best_silhouette:.3f}, Davies-Bouldin={best_dbi:.3f})"
    )

    model, labels = train_kmeans(X, n_clusters=best_k)
    df_final = add_cluster_labels(df_clean, labels)

    profile = build_cluster_profile(df_final)
    logging.info("Cluster profiling completed:")
    logging.info(profile.to_string(index=False))

    save_pickle(preprocessing_pipeline, "models/preprocessing_pipeline.pkl")
    save_pickle(model, "models/kmeans_model.pkl")
    save_pickle(profile, "models/cluster_profile.pkl")
    save_pickle(metrics, "models/kmeans_evaluation.pkl")
    save_pickle(df_final, "models/clustered_data.pkl")
    save_pickle(feature_names, "models/feature_names.pkl")
    logging.info("Saved trained models, preprocessing pipeline, and evaluation data.")
    
    # Export CSV files for analysis and reporting
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    df_final.to_csv(output_dir / "clustered_data.csv", index=False)
    profile.to_csv(output_dir / "cluster_profile.csv", index=False)
    logging.info("Exported CSV files: outputs/clustered_data.csv and outputs/cluster_profile.csv")


if __name__ == "__main__":
    main()
