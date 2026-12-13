"""Forecast charts."""

from typing import Any

import plotly.graph_objects as go

from apps.core.charts import SERIES, style

from .models import ForecastMethod

# A method keeps its colour in every chart.
ACTUAL_COLOUR = SERIES[0]
COLOURS = {
    ForecastMethod.HOLT_WINTERS.value: SERIES[1],
    ForecastMethod.SARIMA.value: SERIES[2],
    ForecastMethod.NAIVE.value: SERIES[3],
}


def _translucent(colour: str, opacity: float = 0.2) -> str:
    """Convert ``#rrggbb`` to an ``rgba()`` fill."""
    red, green, blue = (int(colour[start : start + 2], 16) for start in (1, 3, 5))
    return f"rgba({red}, {green}, {blue}, {opacity})"


def forecast_figure(result: dict[str, Any], value_column: str) -> go.Figure:
    """History, forecast and 95% interval."""
    history, forecast = result["history"], result["forecast"]
    colour = COLOURS[result["method"]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[*forecast["dates"], *reversed(forecast["dates"])],
            y=[*forecast["upper"], *reversed(forecast["lower"])],
            fill="toself",
            fillcolor=_translucent(colour),
            line={"width": 0},
            name="95% interval",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history["dates"],
            y=history["values"],
            mode="lines",
            name="History",
            line={"color": ACTUAL_COLOUR, "width": 2},
            hovertemplate="%{y:,.4~g}",
        )
    )
    # Starting at the last known value keeps the line connected to the history.
    fig.add_trace(
        go.Scatter(
            x=[history["dates"][-1], *forecast["dates"]],
            y=[history["values"][-1], *forecast["values"]],
            mode="lines",
            name=f"Forecast ({ForecastMethod(result['method']).label})",
            line={"color": colour, "width": 2},
            hovertemplate="%{y:,.4~g}",
        )
    )
    style(fig, title=f"Forecast of {value_column}", y_title=value_column, height=460)
    return fig.update_layout(hovermode="x unified")


def holdout_figure(result: dict[str, Any], value_column: str) -> go.Figure:
    """What each method would have predicted for the latest known periods."""
    holdout = result["holdout"]
    fig = go.Figure(
        go.Scatter(
            x=holdout["dates"],
            y=holdout["actual"],
            mode="lines+markers",
            name="Actual",
            line={"color": ACTUAL_COLOUR, "width": 2},
            marker={"size": 8},
            hovertemplate="%{y:,.4~g}",
        )
    )
    for method, colour in COLOURS.items():
        if method not in holdout["predictions"]:
            continue
        fig.add_trace(
            go.Scatter(
                x=holdout["dates"],
                y=holdout["predictions"][method],
                mode="lines",
                name=ForecastMethod(method).label,
                line={"color": colour, "width": 2},
                hovertemplate="%{y:,.4~g}",
            )
        )
    style(fig, title="Test on the latest known values", y_title=value_column, height=420)
    return fig.update_layout(hovermode="x unified")
