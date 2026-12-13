"""Shared look of all Plotly charts."""

from collections.abc import Mapping

import plotly.graph_objects as go

# Colour-blind-safe categorical order. Series take colours in this order.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
PRIMARY = SERIES[0]
SEQUENTIAL = [
    [0.0, "#f3f8fe"],
    [0.25, "#b6d5f8"],
    [0.5, "#6aabf1"],
    [0.75, "#257de0"],
    [1.0, "#0e3d7e"],
]
DIVERGING = [[0.0, "#ec4647"], [0.5, "#efefef"], [1.0, "#257de0"]]

INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def style(
    fig: go.Figure,
    *,
    title: str = "",
    x_title: str = "",
    y_title: str = "",
    height: int = 380,
) -> go.Figure:
    """Apply the common layout to ``fig`` and return it."""
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "font": {"size": 16, "color": INK}},
        font={"family": FONT, "size": 12, "color": MUTED},
        height=height,
        margin={"l": 60, "r": 24, "t": 64 if title else 32, "b": 56},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        bargap=0.08,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1.0},
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True)
    if x_title:
        fig.update_xaxes(title_text=x_title)
    if y_title:
        fig.update_yaxes(title_text=y_title)
    return fig


def render_figures(figures: Mapping[str, go.Figure | None]) -> dict[str, str]:
    """Turn the figures of one page into HTML fragments, skipping missing ones.

    Only the first fragment loads Plotly from the CDN, so a page with several
    charts downloads the library once. Templates must render them in this order.
    """
    html: dict[str, str] = {}
    for name, figure in figures.items():
        if figure is None:
            continue
        html[name] = figure.to_html(
            full_html=False,
            include_plotlyjs=False if html else "cdn",
            config={"displaylogo": False, "responsive": True},
        )
    return html
