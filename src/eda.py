from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set(style="whitegrid", palette="muted")


def dataset_overview(df: pd.DataFrame) -> Dict[str, any]:
    overview = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "statistics": df.describe(include="all", datetime_is_numeric=True).transpose().to_dict(),
    }
    return overview


def plot_distribution(df: pd.DataFrame, column: str, title: str, ax=None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df[column].dropna(), kde=True, bins=20, ax=ax, color="#0072B2")
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    return ax


def plot_gender_distribution(df: pd.DataFrame, ax=None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Gender"].value_counts(dropna=False)
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=["#66c2a5", "#fc8d62"])
    ax.set_title("Gender Distribution")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Count")
    return ax


def plot_scatter(df: pd.DataFrame, x: str, y: str, hue: str = None, title: str = "", ax=None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x=x, y=y, hue=hue, palette="tab10", ax=ax, s=70, alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if hue is not None:
        ax.legend(title=hue)
    return ax


def plot_correlation_matrix(df: pd.DataFrame, features: List[str], ax=None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[features].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation Matrix")
    return ax
