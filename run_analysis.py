from pathlib import Path
import pandas as pd
import plotly.express as px

from src.data_loader import load_data, validate_required_columns
from src.preprocessing import prepare_features
from src.clustering import evaluate_kmeans, train_kmeans, add_cluster_labels
from src.profiling import build_cluster_profile
from src.utils import save_pickle, ensure_directory


def main():
    ensure_directory('outputs/figures')
    ensure_directory('models')

    df, summary = load_data()
    validate_required_columns(df)

    X, pipeline, feature_names, desc = prepare_features(df.copy(), option='B')
    X_transformed = pipeline.transform(X)

    k_values = list(range(2, 11))
    metrics = evaluate_kmeans(X_transformed, k_values)

    fig = px.line(metrics, x='k', y='inertia', markers=True, title='Elbow Curve: Inertia by k')
    fig.write_image('outputs/figures/elbow_inertia.png')
    fig2 = px.line(metrics, x='k', y='silhouette', markers=True, title='Silhouette by k')
    fig2.write_image('outputs/figures/silhouette.png')

    best_k = int(metrics.sort_values(by=['silhouette'], ascending=False).iloc[0]['k'])
    print('Best k chosen by silhouette:', best_k)

    model, labels = train_kmeans(X_transformed, n_clusters=best_k)
    df_labeled = add_cluster_labels(df.copy(), labels)

    fig3 = px.scatter(df_labeled, x='Annual Income (k$)', y='Spending Score (1-100)', color='Cluster', title='Income vs Spending by Cluster')
    fig3.write_image('outputs/figures/income_vs_spending.png')
    fig4 = px.scatter(df_labeled, x='Age', y='Spending Score (1-100)', color='Cluster', title='Age vs Spending by Cluster')
    fig4.write_image('outputs/figures/age_vs_spending.png')

    profile = build_cluster_profile(df_labeled)
    profile.to_csv('outputs/cluster_profile.csv', index=False)
    df_labeled.to_csv('outputs/clustered_data.csv', index=False)

    # Save artifacts
    save_pickle(pipeline, 'models/preprocessing_pipeline_script.pkl')
    save_pickle(model, 'models/kmeans_model_script.pkl')
    save_pickle(profile, 'models/cluster_profile_script.pkl')
    save_pickle(metrics, 'models/kmeans_evaluation_script.pkl')

    print('Analysis complete. Artifacts and figures saved in outputs/ and models/.')


if __name__ == '__main__':
    main()
