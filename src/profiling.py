from typing import Dict, List, Tuple

import pandas as pd

SEGMENT_RULES = [
    ("High Value", lambda row: row["avg_income"] >= 70 and row["avg_spending_score"] >= 70),
    ("Potential Loyal", lambda row: row["avg_income"] >= 70 and row["avg_spending_score"] < 70),
    ("Young Spenders", lambda row: row["avg_age"] < 35 and row["avg_spending_score"] >= 60),
    ("Careful Budget", lambda row: row["avg_income"] < 60 and row["avg_spending_score"] < 55),
]


def build_cluster_profile(df: pd.DataFrame, cluster_column: str = "Cluster") -> pd.DataFrame:
    profile = (
        df.groupby(cluster_column)
        .agg(
            customers=(cluster_column, "count"),
            avg_age=("Age", "mean"),
            avg_income=("Annual Income (k$)", "mean"),
            avg_spending_score=("Spending Score (1-100)", "mean"),
        )
        .reset_index()
    )
    profile["percentage"] = 100 * profile["customers"] / profile["customers"].sum()
    profile = profile.round({"avg_age": 1, "avg_income": 1, "avg_spending_score": 1, "percentage": 1})
    profile["segment_name"] = profile.apply(assign_segment_name, axis=1)
    return profile


def assign_segment_name(row: pd.Series) -> str:
    for name, rule in SEGMENT_RULES:
        if rule(row):
            return name
    return "Balanced Customers"


def build_segment_reports(profile: pd.DataFrame) -> List[Dict[str, str]]:
    reports = []
    for _, row in profile.iterrows():
        reports.append(
            {
                "segment": row["segment_name"],
                "cluster": int(row["Cluster"]),
                "customer_count": int(row["customers"]),
                "customer_percentage": f"{row['percentage']}%",
                "avg_age": f"{row['avg_age']} years",
                "avg_income": f"${row['avg_income']}k",
                "avg_spending_score": f"{row['avg_spending_score']}/100",
                "summary": f"Segment {row['segment_name']} has {row['customer_count']} customers ({row['percentage']}%), average age {row['avg_age']}, average income ${row['avg_income']}k, and average spending score {row['avg_spending_score']}.",
            }
        )
    return reports
