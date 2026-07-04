import json
import pandas as pd
from trend_analysis import detect_emerging_issues, resolution_performance

df = pd.read_csv("/home/claude/complaintiq/data/bank_complaints.csv")
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)

total = len(df)
resolved_pct = round(100 * (df["resolution_status"] == "Resolved").mean(), 1)
escalated_pct = round(100 * (df["resolution_status"] == "Escalated").mean(), 1)
pending_pct = round(100 * (df["resolution_status"] == "Pending").mean(), 1)
avg_tat = round(df[df["resolution_status"] == "Resolved"]["resolution_days"].mean(), 1)

category_counts = df["category"].value_counts().reset_index()
category_counts.columns = ["category", "count"]

monthly_trend = df.groupby(["month", "category"]).size().reset_index(name="count")
months = sorted(df["month"].unique())
trend_by_category = {}
for cat in df["category"].unique():
    sub = monthly_trend[monthly_trend["category"] == cat].set_index("month")["count"]
    trend_by_category[cat] = [int(sub.get(m, 0)) for m in months]

channel_counts = df["channel"].value_counts().reset_index()
channel_counts.columns = ["channel", "count"]

region_counts = df["region"].value_counts().reset_index()
region_counts.columns = ["region", "count"]

status_counts = df["resolution_status"].value_counts().reset_index()
status_counts.columns = ["status", "count"]

priority_counts = df["priority"].value_counts().reset_index()
priority_counts.columns = ["priority", "count"]

alerts = detect_emerging_issues(df)
perf = resolution_performance(df)

output = {
    "kpis": {
        "total": int(total),
        "resolved_pct": resolved_pct,
        "escalated_pct": escalated_pct,
        "pending_pct": pending_pct,
        "avg_tat": avg_tat,
    },
    "months": months,
    "category_counts": category_counts.to_dict(orient="records"),
    "trend_by_category": trend_by_category,
    "channel_counts": channel_counts.to_dict(orient="records"),
    "region_counts": region_counts.to_dict(orient="records"),
    "status_counts": status_counts.to_dict(orient="records"),
    "priority_counts": priority_counts.to_dict(orient="records"),
    "emerging_alerts": alerts,
    "resolution_performance": perf.to_dict(orient="records"),
}

with open("/home/claude/complaintiq/dashboard/dashboard_data.json", "w") as f:
    json.dump(output, f, indent=2, default=str)

print("Dashboard data exported.")
print(json.dumps(output["kpis"], indent=2))
