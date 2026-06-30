"""Executive report composition and standards-compliant PDF export."""
from __future__ import annotations

import io
import re
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.analytics import deterministic_insights, grouped_metrics, kpis, promotion_summary


def build_executive_report(data: pd.DataFrame) -> str:
    stats = kpis(data)
    insights = deterministic_insights(data)
    promo = promotion_summary(data)
    category = grouped_metrics(data, "category")
    strongest = category.iloc[0]
    weakest = category.iloc[-1]
    return f"""# Executive Summary
The active audience contains {stats['total_customers']:,} customers and ${stats['total_revenue']:,.2f} in observed revenue, with an average order value of ${stats['average_order_value']:,.2f} and average rating of {stats['average_rating']:.2f}/5.

# Revenue Analysis
{insights[0]} {insights[2]} These are descriptive associations in the selected data, not causal effects.

# Customer Insights
{insights[3]} {len(promo['eligible']):,} customers meet the transparent loyalty/price-response promotion rule; {len(promo['protect_margin']):,} high-spend non-discount customers should receive value-led treatment.

# Marketing Opportunities
Use controlled tests for category, payment, and shipping incentives. Prioritize incremental margin and revenue per recipient over gross response rate.

# Weak Categories
{weakest['category']} has the lowest observed category revenue at ${weakest['revenue']:,.2f}, compared with ${strongest['revenue']:,.2f} for {strongest['category']}. Diagnose reach, conversion, and assortment before increasing media spend.

# Recommended Campaigns
1. A retention campaign for promotion-eligible loyal customers with a holdout group.\n2. A premium-access campaign for high-spend customers without blanket discounts.\n3. A seasonal {strongest['category']} cross-sell campaign using personalized recommendations.

# Growth Opportunities
Cross-sell from the strongest category, improve the weakest category after validating demand, and test benefits tied to the leading payment and shipping behaviors.

# Future Strategy
Add transaction dates, campaign exposure, cost, channel consent, and margin data. Use randomized holdouts, measure incrementality, retrain segments on a schedule, and monitor segment drift.
"""


def _plain(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"`(.*?)`", r"\1", text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def report_to_pdf(markdown: str, source_name: str = "Active dataset") -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], textColor=colors.HexColor("#5B3FD5"), alignment=TA_CENTER, spaceAfter=10))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading1"], textColor=colors.HexColor("#5B3FD5"), fontSize=15, spaceBefore=12, spaceAfter=7))
    story = [Paragraph("Marketing Insight AI", styles["ReportTitle"]), Paragraph(f"Executive report · {datetime.now():%d %B %Y} · {_plain(source_name)}", styles["BodyText"]), Spacer(1, 8)]
    for block in markdown.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("# "):
            story.append(Paragraph(_plain(block[2:]), styles["Section"]))
        else:
            lines = block.splitlines()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if re.match(r"^\d+\. ", line):
                    story.append(Paragraph("• " + _plain(re.sub(r"^\d+\. ", "", line)), styles["BodyText"]))
                else:
                    story.append(Paragraph(_plain(line), styles["BodyText"]))
                story.append(Spacer(1, 4))
    doc.build(story)
    return buffer.getvalue()

