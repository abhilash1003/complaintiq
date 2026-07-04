"""
ComplaintIQ — Trend & Emerging Issue Detection
Identifies spiking categories (statistical anomaly detection on weekly volumes)
and discovers latent pain-point clusters via unsupervised text clustering.
"""
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

DATA_PATH = "/home/claude/complaintiq/data/bank_complaints.csv"
OUT_JSON = "/home/claude/complaintiq/outputs/trend_insights.json"


def detect_emerging_issues(df, z_threshold=1.5, recent_weeks=4):
    """
    For each category, compute weekly complaint volume, then flag categories
    where recent weeks are a statistically significant spike (z-score) vs
    their own historical baseline. This is the 'emerging issue radar'.
    """
    df["date"] = pd.to_datetime(df["date"])
    df["week"] = df["date"].dt.to_period("W").apply(lambda p: p.start_time)

    weekly = df.groupby(["category", "week"]).size().reset_index(name="count")
    all_weeks = sorted(df["week"].unique())

    alerts = []
    for category in df["category"].unique():
        series = weekly[weekly["category"] == category].set_index("week")["count"]
        series = series.reindex(all_weeks, fill_value=0)

        baseline = series.iloc[:-recent_weeks]
        recent = series.iloc[-recent_weeks:]

        if baseline.std() == 0 or len(baseline) < 4:
            continue

        baseline_mean = baseline.mean()
        baseline_std = baseline.std()
        recent_mean = recent.mean()
        z_score = (recent_mean - baseline_mean) / baseline_std
        pct_change = ((recent_mean - baseline_mean) / max(baseline_mean, 1e-6)) * 100

        if z_score > z_threshold:
            alerts.append({
                "category": category,
                "z_score": round(float(z_score), 2),
                "pct_change_vs_baseline": round(float(pct_change), 1),
                "recent_avg_weekly": round(float(recent_mean), 1),
                "baseline_avg_weekly": round(float(baseline_mean), 1),
                "severity": "Critical" if z_score > 2.5 else "High" if z_score > 2 else "Watch",
            })

    alerts.sort(key=lambda a: a["z_score"], reverse=True)
    return alerts


def discover_pain_point_clusters(df, n_clusters=8):
    """Unsupervised clustering of complaint text to surface granular pain-point
    groupings that cut across the fixed category labels — useful for spotting
    issues the fixed taxonomy doesn't explicitly capture."""
    vectorizer = TfidfVectorizer(max_features=3000, stop_words="english", ngram_range=(1, 2), min_df=3)
    X = vectorizer.fit_transform(df["complaint_text"])

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = km.fit_predict(X)
    df = df.copy()
    df["cluster"] = clusters

    terms = vectorizer.get_feature_names_out()
    order_centroids = km.cluster_centers_.argsort()[:, ::-1]

    cluster_summaries = []
    for i in range(n_clusters):
        top_terms = [terms[ind] for ind in order_centroids[i, :6]]
        size = int((df["cluster"] == i).sum())
        dominant_category = df[df["cluster"] == i]["category"].mode().iloc[0]
        avg_resolution = df[(df["cluster"] == i) & (df["resolution_status"] == "Resolved")]["resolution_days"].mean()
        cluster_summaries.append({
            "cluster_id": i,
            "size": size,
            "top_keywords": top_terms,
            "dominant_category": dominant_category,
            "avg_resolution_days": round(float(avg_resolution), 1) if pd.notna(avg_resolution) else None,
        })

    cluster_summaries.sort(key=lambda c: c["size"], reverse=True)
    return cluster_summaries


def resolution_performance(df):
    """Statistical summary of TAT (turn-around-time) performance per category —
    feeds directly into the policy recommendations."""
    resolved = df[df["resolution_status"] == "Resolved"]
    perf = resolved.groupby("category")["resolution_days"].agg(["mean", "median", "count"]).reset_index()
    perf.columns = ["category", "avg_days", "median_days", "resolved_count"]
    perf["avg_days"] = perf["avg_days"].round(1)
    escalation_rate = df.groupby("category").apply(
        lambda g: round(100 * (g["resolution_status"] == "Escalated").mean(), 1)
    ).reset_index(name="escalation_rate_pct")
    perf = perf.merge(escalation_rate, on="category")
    return perf.sort_values("avg_days", ascending=False)


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)

    print("=== Emerging Issue Alerts ===")
    alerts = detect_emerging_issues(df)
    for a in alerts:
        print(f"  [{a['severity']}] {a['category']}: {a['pct_change_vs_baseline']}% vs baseline (z={a['z_score']})")

    print("\n=== Pain-Point Clusters (unsupervised) ===")
    clusters = discover_pain_point_clusters(df)
    for c in clusters[:5]:
        print(f"  Cluster {c['cluster_id']} (n={c['size']}, dominant: {c['dominant_category']}): {', '.join(c['top_keywords'])}")

    print("\n=== Resolution Performance (worst TAT first) ===")
    perf = resolution_performance(df)
    print(perf.to_string(index=False))

    output = {
        "emerging_issue_alerts": alerts,
        "pain_point_clusters": clusters,
        "resolution_performance": perf.to_dict(orient="records"),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved full trend insights -> {OUT_JSON}")
