"""Evaluation charts of a trained model."""

import plotly.graph_objects as go

from apps.core.charts import AXIS, PRIMARY, SEQUENTIAL, SERIES, style

from .models import TrainedModel

MAX_FEATURES = 15


def evaluation_figures(model: TrainedModel) -> dict[str, go.Figure | None]:
    """Return the charts that fit the problem type, in display order."""
    data = model.evaluation
    if model.job.is_regression:
        target = model.job.target_column
        figures = {
            "predicted": predicted_figure(data["actual"], data["predicted"], target),
            "residuals": residuals_figure(data["actual"], data["predicted"], target),
        }
    else:
        figures = {
            "confusion": confusion_figure(data["confusion"], data["classes"]),
            "roc": roc_figure(data["roc"]),
        }
    figures["importance"] = importance_figure(model.feature_importance)
    return figures


def predicted_figure(actual: list[float], predicted: list[float], target: str) -> go.Figure:
    """Scatter of predictions against the real values."""
    limits = [min([*actual, *predicted]), max([*actual, *predicted])]
    fig = go.Figure(
        [
            go.Scatter(
                x=limits,
                y=limits,
                mode="lines",
                name="Perfect prediction",
                line={"color": AXIS, "width": 2},
                hoverinfo="skip",
            ),
            go.Scatter(
                x=actual,
                y=predicted,
                mode="markers",
                name="Test rows",
                marker={"color": PRIMARY, "size": 8, "opacity": 0.6},
                hovertemplate="Actual %{x:,.4~g}<br>Predicted %{y:,.4~g}<extra></extra>",
            ),
        ]
    )
    return style(
        fig,
        title="Predicted and actual values",
        x_title=f"Actual {target}",
        y_title=f"Predicted {target}",
        height=440,
    )


def residuals_figure(actual: list[float], predicted: list[float], target: str) -> go.Figure:
    """Scatter of the prediction errors."""
    errors = [real - guess for real, guess in zip(actual, predicted, strict=True)]
    fig = go.Figure(
        go.Scatter(
            x=predicted,
            y=errors,
            mode="markers",
            marker={"color": PRIMARY, "size": 8, "opacity": 0.6},
            hovertemplate="Predicted %{x:,.4~g}<br>Error %{y:,.4~g}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color=AXIS, line_width=2)
    return style(
        fig,
        title="Residuals (actual minus predicted)",
        x_title=f"Predicted {target}",
        y_title="Residual",
        height=440,
    )


def confusion_figure(matrix: list[list[int]], classes: list[str]) -> go.Figure:
    """Heatmap of actual against predicted classes."""
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=classes,
            y=classes,
            text=matrix,
            texttemplate="%{text}" if len(classes) <= 15 else None,
            colorscale=SEQUENTIAL,
            zmin=0,
            xgap=2,
            ygap=2,
            colorbar={"title": "Rows"},
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:,} rows<extra></extra>",
        )
    )
    style(
        fig,
        title="Confusion matrix",
        x_title="Predicted",
        y_title="Actual",
        height=max(440, 140 + 32 * len(classes)),
    )
    fig.update_xaxes(type="category", showgrid=False)
    return fig.update_yaxes(type="category", showgrid=False, autorange="reversed")


def roc_figure(curves: list[dict]) -> go.Figure | None:
    """ROC curve per class, or a single curve for two classes."""
    if not curves:
        return None
    fig = go.Figure(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random guess",
            line={"color": AXIS, "width": 2, "dash": "dash"},
            hoverinfo="skip",
        )
    )
    for curve, colour in zip(curves, SERIES, strict=False):
        fig.add_trace(
            go.Scatter(
                x=curve["fpr"],
                y=curve["tpr"],
                mode="lines",
                name=f"{curve['label']} (AUC {curve['auc']:.3f})",
                line={"color": colour, "width": 2},
                hovertemplate="False positives %{x:.1%}<br>True positives %{y:.1%}",
            )
        )
    style(
        fig,
        title="ROC curve",
        x_title="False positive rate",
        y_title="True positive rate",
        height=440,
    )
    # Long class names would collide with the title, so the legend goes below.
    return fig.update_layout(legend={"y": -0.2, "yanchor": "top", "x": 0, "xanchor": "left"})


def importance_figure(importance: list[dict]) -> go.Figure | None:
    """Horizontal bars of the most important features."""
    shown = [item for item in importance if item["importance"] > 0][:MAX_FEATURES]
    if not shown:
        return None
    fig = go.Figure(
        go.Bar(
            x=[item["importance"] for item in shown],
            y=[item["feature"] for item in shown],
            orientation="h",
            marker_color=PRIMARY,
            text=[f"{item['importance'] * 100:.1f}%" for item in shown],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    style(
        fig,
        title="Feature importance",
        x_title="Share of total importance",
        height=max(260, 130 + 32 * len(shown)),
    )
    fig.update_xaxes(tickformat=".0%")
    return fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
