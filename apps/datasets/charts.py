"""Charts of the dataset page."""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from apps.core.charts import DIVERGING, PRIMARY, style

from .io import column_kind

MAX_DISTRIBUTIONS = 12
MAX_CATEGORIES = 10
MAX_CORRELATIONS = 15
GRID_COLUMNS = 3


def distribution_figure(frame: pd.DataFrame) -> go.Figure | None:
    """Draw a small histogram per column: bins for numbers, top values for categories."""
    names = [
        name
        for name in frame.columns
        if frame[name].notna().any() and column_kind(frame[name]) != "datetime"
    ][:MAX_DISTRIBUTIONS]
    if not names:
        return None
    rows = math.ceil(len(names) / GRID_COLUMNS)
    fig = make_subplots(rows=rows, cols=GRID_COLUMNS, subplot_titles=names)
    for index, name in enumerate(names):
        position = {"row": index // GRID_COLUMNS + 1, "col": index % GRID_COLUMNS + 1}
        values = frame[name].dropna()
        if column_kind(values) == "numeric":
            fig.add_trace(_histogram(values), **position)
        else:
            counts = values.value_counts().head(MAX_CATEGORIES)
            fig.add_trace(
                go.Bar(
                    x=counts.index.tolist(),
                    y=counts.tolist(),
                    marker_color=PRIMARY,
                    hovertemplate="%{x}: %{y:,} rows<extra></extra>",
                ),
                **position,
            )
            fig.update_xaxes(type="category", **position)
    style(fig, height=80 + 260 * rows)
    return fig.update_layout(showlegend=False)


def _histogram(values: pd.Series) -> go.Bar:
    """Bin on the server so that the page does not contain every data point."""
    numbers = values.to_numpy(dtype=float)
    bins = int(np.clip(math.sqrt(len(numbers)), 5, 30))
    counts, edges = np.histogram(numbers, bins=bins)
    return go.Bar(
        x=((edges[:-1] + edges[1:]) / 2).tolist(),
        y=counts.tolist(),
        width=(np.diff(edges) * 0.94).tolist(),
        customdata=np.column_stack([edges[:-1], edges[1:]]).tolist(),
        marker_color=PRIMARY,
        hovertemplate=(
            "%{customdata[0]:,.4~g} to %{customdata[1]:,.4~g}: %{y:,} rows<extra></extra>"
        ),
    )


def correlation_targets(frame: pd.DataFrame) -> list[str]:
    """Columns that can be correlated: numbers and two-valued categories."""
    result = []
    for name in frame.columns:
        kind, unique = column_kind(frame[name]), frame[name].nunique()
        if (kind == "numeric" and unique > 1) or (kind == "categorical" and unique == 2):
            result.append(name)
    return result


def correlation_figure(frame: pd.DataFrame, target: str) -> go.Figure | None:
    """Heatmap of the columns that correlate most strongly with ``target``."""
    names = [name for name in correlation_targets(frame) if name != target]
    if not names:
        return None
    numeric = pd.DataFrame({name: _as_numbers(frame[name]) for name in [target, *names]})
    correlations = numeric.corr()
    order = correlations[target].drop(target).abs().sort_values(ascending=False)
    shown = [target, *order.index[: MAX_CORRELATIONS - 1]]
    matrix = correlations.loc[shown, shown].round(2)
    labels = matrix.map(lambda value: "" if pd.isna(value) else f"{value:.2f}")
    fig = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=shown,
            y=shown,
            text=labels.to_numpy(),
            texttemplate="%{text}" if len(shown) <= 12 else None,
            zmin=-1,
            zmax=1,
            colorscale=DIVERGING,
            xgap=2,
            ygap=2,
            colorbar={"title": "r"},
            hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
        )
    )
    style(fig, title=f"Correlation with {target}", height=max(420, 120 + 38 * len(shown)))
    fig.update_yaxes(autorange="reversed", type="category")
    return fig.update_xaxes(type="category")


def _as_numbers(series: pd.Series) -> pd.Series:
    """Encode a two-valued category as 0 and 1."""
    if column_kind(series) == "numeric":
        return series
    codes, _ = pd.factorize(series, sort=True)
    return pd.Series(codes, index=series.index, dtype=float).replace(-1.0, np.nan)
