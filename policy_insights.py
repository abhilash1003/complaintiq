"""
ComplaintIQ — Policy Insight Generator
Translates statistical findings into plain-language policy recommendations
for Top Management (the 'quality policy inputs' component).

This is intentionally rule-based and transparent (not a black-box LLM call)
so every recommendation can be traced back to a specific number — appropriate
for a document that will inform actual bank policy.
"""
import json
import pandas as pd
from trend_analysis import detect_emerging_issues, resolution_performance, discover_pain_point_clusters

DATA_PATH = "/home/claude/complaintiq/data/bank_complaints.csv"
OUT_MD = "/home/claude/complaintiq/outputs/Policy_Brief.md"


def generate_policy_brief(df):
    alerts = detect_emerging_issues(df)
    perf = resolution_performance(df)
    clusters = discover_pain_point_clusters(df)

    lines = []
    lines.append("# Policy Brief — Complaint Trends & Recommended Actions")
    lines.append(f"*For: Top Management | Auto-generated from {len(df):,} complaint records*\n")

    lines.append("## 1. Emerging Risk Areas (Statistically Detected)")
    if alerts:
        for a in alerts:
            lines.append(
                f"- **{a['category']}** is showing a **{a['pct_change_vs_baseline']}% increase** "
                f"in weekly volume versus its historical baseline (severity: {a['severity']}). "
                f"**Recommendation:** Commission a root-cause review of this product/channel within "
                f"the next reporting cycle; consider interim process controls before the next audit."
            )
    else:
        lines.append("- No category is currently showing a statistically significant spike.")
    lines.append("")

    lines.append("## 2. Turnaround Time & Escalation Risk")
    worst = perf.iloc[0]
    high_escalation = perf.sort_values("escalation_rate_pct", ascending=False).iloc[0]
    lines.append(
        f"- **{worst['category']}** has the longest average resolution time "
        f"(**{worst['avg_days']} days**, median {worst['median_days']} days). "
        f"**Recommendation:** Review staffing/SOPs for this category; consider a dedicated "
        f"fast-track lane given RBI's internal ombudsman TAT expectations."
    )
    lines.append(
        f"- **{high_escalation['category']}** has the highest escalation rate "
        f"(**{high_escalation['escalation_rate_pct']}%**) — a proxy for customer dissatisfaction with "
        f"first-level resolution. **Recommendation:** Audit first-response quality/scripting for this category."
    )
    lines.append("")

    lines.append("## 3. Structural Pain Points (Unsupervised Clustering)")
    for c in clusters[:3]:
        lines.append(
            f"- Cluster of **{c['size']} complaints** (dominant category: {c['dominant_category']}) "
            f"is characterized by the terms: *{', '.join(c['top_keywords'][:4])}*. "
            f"Average resolution time for this cluster: "
            f"{c['avg_resolution_days'] if c['avg_resolution_days'] else 'N/A'} days."
        )
    lines.append("")

    lines.append("## 4. Suggested Policy Actions Summary")
    lines.append("| Priority | Action | Owner |")
    lines.append("|---|---|---|")
    if alerts:
        lines.append(f"| P1 | Root-cause investigation: {alerts[0]['category']} | Product Risk / Ops |")
    lines.append(f"| P2 | TAT improvement plan for {worst['category']} | Operations |")
    lines.append(f"| P3 | First-response quality audit for {high_escalation['category']} | Customer Service |")
    lines.append("| P4 | Quarterly re-run of this analysis to track policy action impact | Analytics/COE |")

    content = "\n".join(lines)
    with open(OUT_MD, "w") as f:
        f.write(content)
    print(f"Policy brief saved -> {OUT_MD}")
    return content


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    brief = generate_policy_brief(df)
    print("\n" + brief)
