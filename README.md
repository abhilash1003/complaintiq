# ComplaintIQ — AI-Powered Bank Complaint Analytics Platform

An end-to-end complaint intelligence pipeline built to mirror how a bank's Quality/Policy
function would monitor, classify, and act on customer complaints — built for portfolio
demonstration using synthetic data (no real customer data used or required).

Maps directly to a common banking-analytics brief:

| Requirement | Component |
|---|---|
| a) Data mining & analytics using advanced statistical/ML methods | `src/classifier.py`, `src/trend_analysis.py` |
| b) Systematic classification of complaints, trends & emerging issues | ML classifier + z-score spike detection + K-Means pain-point clustering |
| c) Process automation of report generation from data dump | `src/report_generator.py` → auto-generates Excel + PDF from raw CSV |
| d) Dynamic/interactive real-time dashboard | `dashboard/index.html` (Chart.js, fully client-side) |
| e) Quality policy inputs to Top Management | `src/policy_insights.py` → auto-generated policy brief |

## Architecture

```
complaintiq/
├── data/
│   ├── generate_data.py          # synthetic complaint data generator (6,000 records)
│   └── bank_complaints.csv       # generated dataset
├── src/
│   ├── classifier.py             # TF-IDF + Linear SVM complaint category classifier
│   ├── trend_analysis.py         # z-score spike detection + K-Means pain-point clustering
│   ├── report_generator.py       # automated Excel (openpyxl) + PDF (reportlab) report builder
│   ├── policy_insights.py        # rule-based policy brief generator for management
│   └── export_dashboard_data.py  # aggregates data → dashboard/dashboard_data.json
├── dashboard/
│   ├── index.html                # interactive dashboard (open directly in any browser)
│   └── dashboard_data.json       # pre-aggregated data consumed by the dashboard
└── outputs/                      # generated artifacts (model, reports, plots) land here
```

## How to run

```bash
pip install -r requirements.txt

# 1. Generate synthetic data
python data/generate_data.py

# 2. Train the classifier + confusion matrix
python src/classifier.py

# 3. Run trend/emerging-issue detection + pain-point clustering
python src/trend_analysis.py

# 4. Auto-generate the Excel + PDF reports from the raw dump
python src/report_generator.py

# 5. Generate the policy brief for management
python src/policy_insights.py

# 6. Refresh dashboard data, then open dashboard/index.html in any browser
python src/export_dashboard_data.py
```

## Design notes & honest caveats (worth knowing before an interview)

- **Data is synthetic and template-generated.** The classifier hits ~100% accuracy here
  because the underlying templates use category-specific vocabulary. On real, messy
  free-text complaints, a well-tuned TF-IDF+SVM pipeline like this realistically lands
  around 85–93% accuracy — still strong, but I'd say that explicitly if asked. Swapping
  in a real complaint dump (RBI/bank CRM export) is a drop-in replacement — the pipeline
  doesn't change, only `data/bank_complaints.csv`.
- **Emerging-issue detection is intentionally simple and explainable** (rolling z-score
  vs. baseline), not a black-box model — this is a deliberate choice for a use case that
  feeds real policy decisions: every alert traces back to a specific, auditable number.
- **The dashboard is a static, self-contained HTML file** (Chart.js via CDN, no backend).
  This keeps the demo trivially easy to share (open the file, or host on GitHub Pages),
  while remaining structurally identical to what you'd wire up to a live database via a
  small Flask/FastAPI API in a production setting.
- **The K-Means clustering** surfaces pain points that cut across the fixed category
  taxonomy — useful for catching issues the predefined categories don't explicitly name.

## Tech stack
Python · pandas · scikit-learn (TF-IDF, LinearSVC, K-Means) · matplotlib · openpyxl ·
reportlab · Chart.js · HTML/CSS/JS

## Possible extensions
- Swap rule-based policy brief for an LLM-generated summary (grounded in the same stats)
- Add sentiment trend tracking over time per category
- Wire the dashboard to a live database via a small FastAPI backend
- Add a Streamlit/Gradio version for a fully interactive filterable UI
