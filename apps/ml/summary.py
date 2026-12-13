"""Plain-language results and the downloadable model card."""

from apps.core.formatting import format_number

from .metrics import CLASSIFICATION_COLUMNS, REGRESSION_COLUMNS
from .models import TrainedModel, TrainingJob


def format_metric(value: float | None, style: str) -> str:
    """Format a metric as a number, a percentage or a ratio."""
    if value is None:
        return "–"
    if style == "percent":
        return f"{value * 100:.1f}%"
    return f"{value:.3f}" if style == "ratio" else format_number(value)


def metric_columns(job: TrainingJob) -> list[tuple[str, str, str]]:
    """Return key, title and style of the metrics for this problem type."""
    return REGRESSION_COLUMNS if job.is_regression else CLASSIFICATION_COLUMNS


def metric_list(model: TrainedModel) -> list[tuple[str, str]]:
    """Return title and formatted value of each test metric."""
    return [
        (title, format_metric(model.metrics.get(key), style))
        for key, title, style in metric_columns(model.job)
    ]


def cv_text(model: TrainedModel) -> str:
    """Format the cross-validation score, for example ``91.2% ± 1.1%``."""
    style = "number" if model.job.is_regression else "percent"
    mean = format_metric(model.metrics.get("cv_mean"), style)
    return f"{mean} ± {format_metric(model.metrics.get('cv_std'), style)}"


def cv_title(job: TrainingJob) -> str:
    """Name of the cross-validation column."""
    return "Cross-validated RMSE" if job.is_regression else "Cross-validated F1"


def describe_model(model: TrainedModel) -> str:
    """Explain how good a model is, without statistics vocabulary."""
    job, metrics = model.job, model.metrics
    intro = "The best model is" if model.is_best else "This model is"
    sentences = [f"{intro} {model.algorithm}."]
    if job.is_regression:
        sentences.append(
            f"On average its {job.target_column} predictions are off by "
            f"{format_number(metrics['mae'])}."
        )
        r2 = metrics.get("r2")
        if r2 is not None and r2 > 0:
            sentences.append(f"It explains {r2 * 100:.0f}% of the differences between rows.")
        elif r2 is not None:
            sentences.append(
                "That is no better than always guessing the average, so do not rely on it."
            )
    else:
        sentences.append(
            f"It predicts {job.target_column} correctly for "
            f"{metrics['accuracy'] * 100:.1f}% of the test rows."
        )
        totals = [sum(row) for row in model.evaluation.get("confusion", [])]
        if sum(totals):
            baseline = max(totals) / sum(totals)
            sentences.append(
                f"Always guessing the most common value would be right {baseline * 100:.1f}% "
                "of the time."
            )
    if model.feature_importance and model.feature_importance[0]["importance"] > 0:
        sentences.append(
            f"The most important factor is {model.feature_importance[0]['feature']}."
        )
    return " ".join(sentences)


def model_card(model: TrainedModel) -> str:
    """Return the model card as Markdown."""
    job = model.job
    parameters = model.metrics.get("parameters") or {}
    lines = [
        f"# {model.name}",
        "",
        describe_model(model),
        "",
        "## Details",
        "",
        f"- Algorithm: {model.algorithm}",
        f"- Problem type: {job.problem_type}",
        f"- Dataset: {job.dataset.name}",
        f"- Target: {job.target_column}",
        f"- Trained: {model.created_at:%Y-%m-%d %H:%M} UTC in {model.training_seconds:.1f} seconds",
        f"- Training rows: {job.train_rows:,}",
        f"- Test rows: {job.test_rows:,}",
        f"- Random seed: {job.random_seed}",
        f"- Tuned: {'yes' if job.tune_hyperparameters else 'no'}",
        *(f"- Parameter {name}: {value}" for name, value in sorted(parameters.items())),
        "",
        "## Metrics on the test rows",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        *(f"| {title} | {value} |" for title, value in metric_list(model)),
        f"| {cv_title(job)} (training rows) | {cv_text(model)} |",
        "",
        "## Features",
        "",
        "| Feature | Type | Importance |",
        "| --- | --- | --- |",
    ]
    shares = {item["feature"]: item["importance"] for item in model.feature_importance}
    for spec in job.feature_schema:
        share = shares.get(spec["name"])
        shown = "–" if share is None else f"{share * 100:.1f}%"
        name = spec["name"].replace("|", "\\|")
        lines.append(f"| {name} | {spec['kind']} | {shown} |")
    if job.notes:
        lines += ["", "## Notes", "", *(f"- {note}" for note in job.notes)]
    lines += [
        "",
        "## Loading the file",
        "",
        "The .joblib file holds a dictionary with the fitted scikit-learn pipeline under",
        "`pipeline`. Load it with `joblib.load` in an environment with the same package",
        "versions and the PredictLab source code on the Python path. Only load joblib",
        "files that you trust.",
        "",
    ]
    return "\n".join(lines)
