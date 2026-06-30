"""Plotly chart factories with a consistent visual language."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.analytics import grouped_metrics


COLORS = ["#7C5CFC", "#24C8A5", "#FFB547", "#FF6B8A", "#52A8FF", "#A78BFA"]


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=COLORS,
        legend_title_text="",
        hoverlabel=dict(namelength=-1),
    )
    return fig


def revenue_bar(data: pd.DataFrame, dimension: str, title: str, top: int | None = None) -> go.Figure:
    grouped = grouped_metrics(data, dimension)
    if top:
        grouped = grouped.head(top)
    fig = px.bar(grouped, x=dimension, y="revenue", color="revenue", title=title, color_continuous_scale=["#27214B", "#7C5CFC"])
    fig.update_layout(coloraxis_showscale=False)
    fig.update_yaxes(title="Revenue ($)")
    return style(fig)


def distribution_donut(data: pd.DataFrame, dimension: str, title: str) -> go.Figure:
    grouped = data[dimension].value_counts(dropna=False).rename_axis(dimension).reset_index(name="customers")
    fig = px.pie(grouped, names=dimension, values="customers", hole=.58, title=title, color_discrete_sequence=COLORS)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return style(fig)

