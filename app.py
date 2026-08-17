import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.exceptions import NotFittedError

from src.clustering import add_cluster_labels, cluster_centers_df
from src.data_loader import load_data, validate_required_columns
from src.preprocessing import build_preprocessing_pipeline, clean_data, select_features, transform_new_customer
from src.profiling import build_cluster_profile, build_segment_reports
from src.utils import load_pickle


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

MODEL_PATH = Path("models/kmeans_model.pkl")
PIPELINE_PATH = Path("models/preprocessing_pipeline.pkl")
PROFILE_PATH = Path("models/cluster_profile.pkl")
FEATURES_PATH = Path("models/feature_names.pkl")


@st.cache_data
def load_saved_objects() -> Dict[str, object]:
    if not MODEL_PATH.exists() or not PIPELINE_PATH.exists() or not FEATURES_PATH.exists() or not PROFILE_PATH.exists():
        raise FileNotFoundError(
            "Required model artifacts are missing. Run `python train.py` after placing the dataset in the data/ folder."
        )
    return {
        "model": load_pickle(str(MODEL_PATH)),
        "pipeline": load_pickle(str(PIPELINE_PATH)),
        "profile": load_pickle(str(PROFILE_PATH)),
        "features": load_pickle(str(FEATURES_PATH)),
    }


def render_header() -> None:
    st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
    st.title("Customer Segmentation Dashboard")
    st.markdown(
        "This dashboard presents customer clustering analysis using the Mall Customers dataset, with segment profiles and actionable marketing recommendations."
    )


def render_sidebar() -> str:
    st.sidebar.title("Navigation")
    return st.sidebar.radio(
        "Go to",
        [
            "Overview",
            "Dataset Explorer",
            "Segmentation Analysis",
            "Segment Profiles",
            "Business Insights",
            "New Customer Assignment",
        ],
    )


def display_dataset_insights(df: pd.DataFrame) -> None:
    st.subheader("Dataset Overview")
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    st.dataframe(df.head(10))
    st.write(df.describe(include="all"))
    st.write("Missing values:")
    st.write(df.isna().sum())
    st.write("Duplicate rows:")
    st.write(int(df.duplicated().sum()))


def display_kpi_cards(df: pd.DataFrame, profile: pd.DataFrame, metrics: pd.DataFrame) -> None:
    avg_income = df["Annual Income (k$)"].mean()
    avg_spending = df["Spending Score (1-100)"].mean()
    best_silhouette = float(metrics["silhouette"].max()) if not metrics.empty else np.nan

    st.metric("Total Customers", df.shape[0])
    st.metric("Segments", profile.shape[0])
    st.metric("Average Income (k$)", f"{avg_income:.1f}")
    st.metric("Average Spending Score", f"{avg_spending:.1f}")
    st.metric("Best Silhouette", f"{best_silhouette:.3f}")


def render_overview(df: pd.DataFrame, profile: pd.DataFrame, metrics: pd.DataFrame) -> None:
    st.header("Overview")
    display_kpi_cards(df, profile, metrics)

    with st.expander("Key findings"):
        st.write(
            "The customer segmentation model uses K-Means clustering on Age, Annual Income, and Spending Score. "
            "Segments are defined based on customer demographics and purchasing behavior to support targeted marketing strategies."
        )


def render_dataset_tab(df: pd.DataFrame) -> None:
    st.header("Dataset Explorer")
    display_dataset_insights(df)
    st.subheader("Feature Distributions")
    fig = px.histogram(df, x="Age", nbins=20, title="Age Distribution")
    st.plotly_chart(fig, use_container_width=True)
    fig = px.histogram(df, x="Annual Income (k$)", nbins=20, title="Annual Income Distribution")
    st.plotly_chart(fig, use_container_width=True)
    fig = px.histogram(df, x="Spending Score (1-100)", nbins=20, title="Spending Score Distribution")
    st.plotly_chart(fig, use_container_width=True)
    fig = px.bar(df["Gender"].value_counts().reset_index(), x="index", y="Gender", title="Gender Distribution")
    st.plotly_chart(fig, use_container_width=True)


def render_segmentation_tab(df: pd.DataFrame, model, pipeline, feature_names: List[str], metrics: pd.DataFrame) -> None:
    st.header("Segmentation Analysis")
    st.write("K-Means cluster analysis uses the pre-trained model and scaled feature pipeline.")
    st.write(metrics)
    fig = px.line(metrics, x="k", y="inertia", markers=True, title="Elbow Curve: Inertia by Number of Clusters")
    st.plotly_chart(fig, use_container_width=True)
    fig = px.line(metrics, x="k", y="silhouette", markers=True, title="Silhouette Score by Number of Clusters")
    st.plotly_chart(fig, use_container_width=True)

    df_labeled = df.copy()
    df_labeled["Cluster"] = model.predict(pipeline.transform(df[feature_names]))
    fig = px.scatter(
        df_labeled,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="Cluster",
        title="Annual Income vs Spending Score by Cluster",
        symbol="Cluster",
    )
    st.plotly_chart(fig, use_container_width=True)
    fig = px.scatter(
        df_labeled,
        x="Age",
        y="Spending Score (1-100)",
        color="Cluster",
        title="Age vs Spending Score by Cluster",
        symbol="Cluster",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_profiles_tab(profile: pd.DataFrame) -> None:
    st.header("Customer Segment Profiles")
    st.dataframe(profile)
    for _, row in profile.iterrows():
        with st.expander(f"Segment {row['Cluster']}: {row['segment_name']}"):
            st.write(
                f"Customers: {int(row['customers'])} ({row['percentage']}%), "
                f"Average Age: {row['avg_age']} years, "
                f"Average Income: ${row['avg_income']}k, "
                f"Average Spending Score: {row['avg_spending_score']}"
            )


def render_insights_tab(profile: pd.DataFrame) -> None:
    st.header("Business Insights")
    for _, row in profile.iterrows():
        st.subheader(f"{row['segment_name']} (Cluster {int(row['Cluster'])})")
        if row["segment_name"] == "High Value":
            st.write(
                "High-value customers have above-average income and spending. Prioritize loyalty rewards, premium offers, and exclusive experiences."
            )
        elif row["segment_name"] == "Potential Loyal":
            st.write(
                "Customers with strong income but moderate spending can be encouraged with targeted bundles, loyalty programs, and personalized premium promotions."
            )
        elif row["segment_name"] == "Young Spenders":
            st.write(
                "Young spenders show strong engagement. Use social channels, mobile promotions, and limited-time offers to boost retention."
            )
        else:
            st.write(
                "Balanced customers are stable and may respond well to value-oriented offers and broader engagement campaigns."
            )


def render_prediction_tab(model, pipeline, features: List[str], profile: pd.DataFrame) -> None:
    st.header("New Customer Assignment")
    st.write("Enter a new customer profile and assign it to the nearest existing segment.")
    with st.form("new_customer_form"):
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        income = st.number_input("Annual Income (k$)", min_value=0, max_value=300, value=60)
        spending = st.number_input("Spending Score (1-100)", min_value=1, max_value=100, value=50)
        submitted = st.form_submit_button("Assign Segment")

    if submitted:
        new_data = pd.DataFrame([
            {"Age": age, "Gender": gender, "Annual Income (k$)": income, "Spending Score (1-100)": spending}
        ])
        try:
            transformed = transform_new_customer(pipeline, new_data, features)
            cluster = int(model.predict(transformed)[0])
            segment_info = profile[profile["Cluster"] == cluster].iloc[0]
            st.success(f"Assigned to Cluster {cluster}: {segment_info['segment_name']}")
            st.write(segment_info.to_dict())
        except NotFittedError:
            st.error("Model or preprocessing pipeline is not fitted. Retrain using train.py.")
        except Exception as ex:
            st.error(f"Error assigning cluster: {ex}")


def main() -> None:
    render_header()
    try:
        df, summary = load_data()
        validate_required_columns(df)
        artifacts = load_saved_objects()
        model = artifacts["model"]
        pipeline = artifacts["pipeline"]
        profile = artifacts["profile"]
        features = artifacts["features"]
        metrics = load_pickle(str(Path("models/kmeans_evaluation.pkl")))

        page = render_sidebar()
        if page == "Overview":
            render_overview(df, profile, metrics)
        elif page == "Dataset Explorer":
            render_dataset_tab(df)
        elif page == "Segmentation Analysis":
            render_segmentation_tab(df, model, pipeline, features, metrics)
        elif page == "Segment Profiles":
            render_profiles_tab(profile)
        elif page == "Business Insights":
            render_insights_tab(profile)
        elif page == "New Customer Assignment":
            render_prediction_tab(model, pipeline, features, profile)
    except FileNotFoundError as file_err:
        st.error(str(file_err))
    except Exception as ex:
        st.error(f"Unexpected error: {ex}")


if __name__ == "__main__":
    main()
