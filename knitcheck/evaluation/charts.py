"""Plotly figures built from the result files. No numbers are written here."""
from __future__ import annotations

import plotly.graph_objects as go

from knitcheck.schema import COLOURS, LABELS, MODEL_COLOURS, MODEL_LABELS

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e4"


def _style(fig: go.Figure, height: int, percent: bool, y_title="", x_title="", legend=True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=34 if legend else 12, b=8), plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        font=dict(family="Source Sans Pro, Arial, sans-serif", size=13, color=INK), showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", xanchor="left"), hoverlabel=dict(bgcolor="#ffffff"),
        barcornerradius=4, bargap=0.45, bargroupgap=0.08)
    fig.update_xaxes(title=x_title, showgrid=False, linecolor=GRID, tickfont_color=MUTED, title_font_color=MUTED)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    if percent:
        fig.update_yaxes(tickformat=".0%", range=[0, 1.08], tickvals=[0, .25, .5, .75, 1])
    return fig


def model_bars(groups: list[str], values: dict[str, list], intervals: dict[str, list] | None = None, height=330,
               percent=True, unit="") -> go.Figure:
    """One bar per model in every group; whiskers are 95% intervals."""
    fig = go.Figure()
    for kind, v in values.items():
        ci = (intervals or {}).get(kind)
        err = None
        if ci:
            err = dict(type="data", symmetric=False, color="#8a8a8a", thickness=1.2, width=3,
                       array=[c[1] - x if c and x is not None else 0 for c, x in zip(ci, v)],
                       arrayminus=[x - c[0] if c and x is not None else 0 for c, x in zip(ci, v)])
        fig.add_bar(name=MODEL_LABELS[kind], x=groups, y=v, marker_color=MODEL_COLOURS[kind], error_y=err, width=0.27,
                    hovertemplate="%{x}<br>" + MODEL_LABELS[kind] + ": %{y" + (":.1%" if percent else ":.1f") + "}" + unit + "<extra></extra>",
                    # labels sit at the foot of the bar, clear of the whiskers
                    text=["" if x is None else f"{x:.0%}" if percent else f"{x:.0f}{unit}" for x in v],
                    textposition="inside", insidetextanchor="start", textfont_color="#ffffff", textangle=0, constraintext="none")
    return _style(fig, height, percent)


def model_lines(x: dict[str, list], y: dict[str, list], x_title: str, height=330, reference: tuple | None = None,
                hover_x="%{x}") -> go.Figure:
    fig = go.Figure()
    for kind in y:
        fig.add_scatter(name=MODEL_LABELS[kind], x=x[kind], y=y[kind], mode="lines+markers",
                        line=dict(color=MODEL_COLOURS[kind], width=2), marker=dict(size=8, line=dict(width=2, color="#ffffff")),
                        hovertemplate=f"{MODEL_LABELS[kind]}<br>{hover_x}: %{{y:.1%}}<extra></extra>")
    if reference:
        fig.add_hline(y=reference[0], line=dict(color=MUTED, width=1.5, dash="dash"), annotation_text=reference[1],
                      annotation_font_color=MUTED)
    fig.update_layout(hovermode="x unified")
    return _style(fig, height, True, x_title=x_title)


def category_bars(counts: dict[str, int], height=None) -> go.Figure:
    """Defects per category, always in the same order and colour."""
    keys = list(counts)[::-1]
    fig = go.Figure(go.Bar(x=[counts[k] for k in keys], y=[LABELS[k] for k in keys], orientation="h", width=0.5,
                           marker_color=[COLOURS[k] for k in keys], text=[counts[k] for k in keys], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x}<extra></extra>"))
    fig = _style(fig, height or 34 * len(keys) + 26, False, legend=False)
    fig.update_xaxes(visible=False, range=[0, max(1, *counts.values()) * 1.15])
    fig.update_yaxes(showgrid=False, tickfont_color=INK)
    fig.update_layout(margin=dict(l=4, r=24, t=4, b=4))
    return fig


def roll_map(defects: list[dict], length_m: float, width_mm: float) -> go.Figure:
    """Where the defects lie on the inspected strip."""
    fig = go.Figure()
    for c in dict.fromkeys(d["category"] for d in defects):
        part = [d for d in defects if d["category"] == c]
        fig.add_scatter(name=LABELS[c], x=[d["position_m"] for d in part], y=[d["across_mm"] for d in part], mode="markers",
                        marker=dict(size=11, color=COLOURS[c], line=dict(width=2, color="#ffffff")),
                        customdata=[[d["number"], d["confidence"]] for d in part],
                        hovertemplate="No. %{customdata[0]}, " + LABELS[c] +
                                      "<br>%{x:.2f} m along, %{y:.0f} mm across<br>confidence %{customdata[1]:.2f}<extra></extra>")
    fig = _style(fig, 220, False, "Across (mm)", "Position along the roll (m)")
    fig.update_layout(plot_bgcolor="#f7f7f5", showlegend=True)
    fig.update_xaxes(range=[0, max(length_m, 0.1)])
    fig.update_yaxes(range=[0, max(width_mm, 1)], gridcolor="#ececea")
    return fig
