"""
ComplaintIQ — Automated Report Generator
Takes a raw complaints data dump (CSV) and automatically produces:
  1. A multi-sheet Excel operational report (for ops/analytics teams)
  2. A PDF executive summary (for Top Management)
This is the 'process automation of report generation' component.
"""
import pandas as pd
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from trend_analysis import detect_emerging_issues, resolution_performance
from classifier import classify_new_complaint  # noqa: F401  (kept for pipeline use elsewhere)

DATA_PATH = "/home/claude/complaintiq/data/bank_complaints.csv"
EXCEL_OUT = "/home/claude/complaintiq/outputs/Complaint_Operational_Report.xlsx"
PDF_OUT = "/home/claude/complaintiq/outputs/Executive_Summary_Report.pdf"

HEADER_FILL = PatternFill(start_color="1B2A38", end_color="1B2A38", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)


def _write_df_sheet(ws, df, title):
    ws.title = title
    ws.append(list(df.columns))
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center")
    for row in df.itertuples(index=False):
        ws.append(list(row))
    for col_cells in ws.columns:
        max_len = max(len(str(c.value)) for c in col_cells if c.value is not None)
        ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 2, 10), 45)


def generate_excel_report(df):
    wb = Workbook()

    # Sheet 1: Category summary
    ws1 = wb.active
    cat_summary = df["category"].value_counts().reset_index()
    cat_summary.columns = ["Category", "Total Complaints"]
    _write_df_sheet(ws1, cat_summary, "Category Summary")

    chart = BarChart()
    chart.title = "Complaints by Category"
    chart.y_axis.title = "Count"
    data = Reference(ws1, min_col=2, min_row=1, max_row=len(cat_summary) + 1)
    cats = Reference(ws1, min_col=1, min_row=2, max_row=len(cat_summary) + 1)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    ws1.add_chart(chart, "E2")

    # Sheet 2: Channel x Region breakdown
    ws2 = wb.create_sheet()
    pivot = pd.crosstab(df["region"], df["channel"]).reset_index()
    _write_df_sheet(ws2, pivot, "Region x Channel")

    # Sheet 3: Resolution performance
    ws3 = wb.create_sheet()
    perf = resolution_performance(df)
    _write_df_sheet(ws3, perf, "Resolution Performance")

    # Sheet 4: Raw data (first 2000 rows, so file stays lightweight)
    ws4 = wb.create_sheet()
    _write_df_sheet(ws4, df.head(2000), "Raw Data (sample)")

    wb.save(EXCEL_OUT)
    print(f"Excel operational report saved -> {EXCEL_OUT}")


def generate_pdf_summary(df):
    doc = SimpleDocTemplate(PDF_OUT, pagesize=A4,
                             topMargin=2 * cm, bottomMargin=2 * cm,
                             leftMargin=2 * cm, rightMargin=2 * cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleStyle", parent=styles["Title"], fontSize=18,
                                  textColor=colors.HexColor("#1B2A38"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=colors.HexColor("#1B2A38"))
    body = styles["BodyText"]

    story = []
    story.append(Paragraph("Bank Complaint Analytics — Executive Summary", title_style))
    story.append(Paragraph(f"Report generated: {datetime.now().strftime('%d %B %Y')}", body))
    story.append(Spacer(1, 0.6 * cm))

    total = len(df)
    resolved_pct = round(100 * (df["resolution_status"] == "Resolved").mean(), 1)
    escalated_pct = round(100 * (df["resolution_status"] == "Escalated").mean(), 1)
    avg_tat = df[df["resolution_status"] == "Resolved"]["resolution_days"].mean()

    story.append(Paragraph("Key Metrics", h2))
    metrics_table = Table([
        ["Total Complaints", f"{total:,}"],
        ["Resolution Rate", f"{resolved_pct}%"],
        ["Escalation Rate", f"{escalated_pct}%"],
        ["Average Turnaround Time", f"{avg_tat:.1f} days"],
    ], colWidths=[8 * cm, 6 * cm])
    metrics_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F4F6F8")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5DC")),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 0.6 * cm))

    story.append(Paragraph("Top Complaint Categories", h2))
    cat_counts = df["category"].value_counts().head(5)
    cat_data = [["Category", "Complaints", "% of Total"]]
    for cat, count in cat_counts.items():
        cat_data.append([cat, str(count), f"{round(100 * count / total, 1)}%"])
    cat_table = Table(cat_data, colWidths=[9 * cm, 3 * cm, 3 * cm])
    cat_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B2A38")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5DC")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(cat_table)
    story.append(Spacer(1, 0.6 * cm))

    story.append(Paragraph("Emerging Issue Alerts (Statistical Spike Detection)", h2))
    alerts = detect_emerging_issues(df)
    if alerts:
        alert_data = [["Category", "Severity", "% Change vs Baseline", "Z-Score"]]
        for a in alerts:
            alert_data.append([a["category"], a["severity"],
                                f"{a['pct_change_vs_baseline']}%", str(a["z_score"])])
        alert_table = Table(alert_data, colWidths=[7 * cm, 3 * cm, 4 * cm, 2 * cm])
        alert_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#C1494C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5DC")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        story.append(alert_table)
    else:
        story.append(Paragraph("No statistically significant spikes detected this period.", body))

    doc.build(story)
    print(f"PDF executive summary saved -> {PDF_OUT}")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    generate_excel_report(df)
    generate_pdf_summary(df)
