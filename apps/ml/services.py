"""Training jobs and model management."""

import logging
import tempfile
from pathlib import Path
from typing import Any

import joblib
from celery.exceptions import SoftTimeLimitExceeded
from django.conf import settings
from django.contrib.auth.models import AbstractBaseUser
from django.core.files.base import File
from django.db import transaction

from apps.core.exceptions import UserFacingError
from apps.core.serialization import json_safe
from apps.datasets.models import ColumnProfile, Dataset
from apps.datasets.services import load_frame

from .detection import detect_problem_type
from .models import ProblemType, TrainedModel, TrainingJob
from .registry import Algorithm, algorithms_for
from .training import FittedModel, TrainingData, fit_algorithm, split_data

logger = logging.getLogger(__name__)


def suggest_problem_type(target: ColumnProfile) -> ProblemType:
    """Detect the problem type of a target column."""
    return detect_problem_type(
        is_numeric=target.is_numeric,
        unique_count=target.unique_count,
        row_count=target.dataset.row_count - target.null_count,
    )


def target_candidates(dataset: Dataset) -> list[ColumnProfile]:
    """Return the columns that can be predicted."""
    return [
        column
        for column in dataset.columns.all()
        if not (column.is_datetime or column.is_id_like or column.is_constant)
    ]


def suggest_features(dataset: Dataset, target: str) -> list[str]:
    """Return all useful columns: no target, identifiers or constant columns."""
    return [
        column.name
        for column in dataset.columns.all()
        if column.name != target and not column.is_id_like and not column.is_constant
    ]


def create_training_job(
    owner: AbstractBaseUser,
    dataset: Dataset,
    *,
    target: str,
    features: list[str],
    problem_type: str,
    test_size: float = 0.2,
    random_seed: int | None = None,
    tune_hyperparameters: bool = False,
) -> TrainingJob:
    """Validate the choices and store a pending job."""
    known = set(dataset.columns.values_list("name", flat=True))
    unknown = [name for name in [target, *features] if name not in known]
    if unknown:
        raise UserFacingError(f"Unknown columns: {', '.join(unknown)}.")
    if not features:
        raise UserFacingError("Choose at least one feature column.")
    if target in features:
        raise UserFacingError("The target column cannot also be a feature.")
    return TrainingJob.objects.create(
        owner=owner,
        dataset=dataset,
        target_column=target,
        feature_columns=features,
        problem_type=problem_type,
        test_size=test_size,
        random_seed=settings.ML_RANDOM_SEED if random_seed is None else random_seed,
        tune_hyperparameters=tune_hyperparameters,
    )


def run_training(job: TrainingJob) -> None:
    """Train every algorithm, store the models and mark the best one."""
    data = split_data(
        load_frame(job.dataset),
        target=job.target_column,
        features=job.feature_columns,
        problem_type=job.problem_type,
        test_size=job.test_size,
        seed=job.random_seed,
        max_rows=settings.ML_MAX_TRAINING_ROWS,
    )
    job.feature_schema = data.schema
    job.train_rows, job.test_rows = len(data.x_train), len(data.x_test)
    job.notes = list(data.notes)
    job.save(update_fields=["feature_schema", "train_rows", "test_rows", "notes"])

    scores: dict[int, float] = {}
    for algorithm in algorithms_for(job.problem_type):
        try:
            fitted = fit_algorithm(
                algorithm,
                data,
                problem_type=job.problem_type,
                seed=job.random_seed,
                tune=job.tune_hyperparameters,
                n_jobs=settings.ML_N_JOBS,
            )
        except SoftTimeLimitExceeded:
            raise
        except Exception:
            # One failing algorithm should not cost the user the other results.
            logger.exception("%s failed in training job %s", algorithm.label, job.pk)
            job.notes.append(f"{algorithm.label} could not be trained on this data.")
            job.save(update_fields=["notes"])
            continue
        model = _store_model(job, algorithm, data, fitted)
        scores[model.pk] = fitted.cv_score
        logger.info("Job %s: %s trained in %.1fs", job.pk, algorithm.label, fitted.seconds)

    if not scores:
        raise UserFacingError("None of the algorithms could be trained on this data.")
    # The ranking uses cross-validation on training rows. Choosing by the test
    # rows would make the reported test metrics look better than they are.
    best = job.models.get(pk=max(scores, key=scores.__getitem__))
    best.is_best = True
    best.save(update_fields=["is_best"])
    if not TrainedModel.objects.filter(job__dataset=job.dataset, is_active=True).exists():
        activate_model(best)


def _store_model(
    job: TrainingJob, algorithm: Algorithm, data: TrainingData, fitted: FittedModel
) -> TrainedModel:
    """Write the joblib file and the database row."""
    model = TrainedModel(
        job=job,
        name=f"{job.target_column[:100]} · {algorithm.label}",
        algorithm=algorithm.label,
        metrics=json_safe(fitted.metrics),
        evaluation=json_safe(fitted.evaluation),
        feature_importance=json_safe(fitted.importance),
        training_seconds=round(fitted.seconds, 2),
    )
    bundle = {
        "pipeline": fitted.pipeline,
        "classes": data.classes,
        "schema": data.schema,
        "target": job.target_column,
        "problem_type": str(job.problem_type),
        "algorithm": algorithm.label,
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.joblib"
        joblib.dump(bundle, path, compress=3)
        with path.open("rb") as handle:
            model.model_file.save(path.name, File(handle), save=False)
    model.save()
    return model


def load_bundle(model: TrainedModel) -> dict[str, Any]:
    """Load the fitted pipeline.

    joblib files can run code when loaded, so this only ever reads files that
    this app wrote itself. Users can download models but never upload them.
    """
    try:
        return joblib.load(model.model_file.path)
    except FileNotFoundError as error:
        raise UserFacingError(
            "The file of this model is missing. Please train it again."
        ) from error


def activate_model(model: TrainedModel) -> None:
    """Make ``model`` the only active model of its dataset."""
    with transaction.atomic():
        # Locking the dataset makes parallel activations wait for each other.
        dataset = Dataset.objects.select_for_update().get(pk=model.job.dataset_id)
        TrainedModel.objects.filter(job__dataset=dataset, is_active=True).update(is_active=False)
        model.is_active = True
        model.save(update_fields=["is_active"])
