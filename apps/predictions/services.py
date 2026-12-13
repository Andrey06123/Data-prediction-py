"""Single and batch predictions."""

import logging
from typing import Any

import pandas as pd
from django.contrib.auth.models import AbstractBaseUser
from django.core.files.base import ContentFile
from django.core.files.uploadedfile import UploadedFile

from apps.core.serialization import json_safe
from apps.datasets.io import read_table
from apps.ml.inference import PREDICTION, PROBABILITY_PREFIX, predict_frame
from apps.ml.models import TrainedModel

from .models import BatchPrediction, Prediction

logger = logging.getLogger(__name__)


def predict_one(
    owner: AbstractBaseUser, model: TrainedModel, values: dict[str, Any]
) -> Prediction:
    """Predict one row and store it in the history."""
    frame = pd.DataFrame([values], columns=[spec["name"] for spec in model.schema], dtype=object)
    row = predict_frame(model, frame).iloc[0]
    probabilities = [
        {"label": name.removeprefix(PROBABILITY_PREFIX), "probability": row[name]}
        for name in row.index
        if name != PREDICTION
    ]
    probabilities.sort(key=lambda item: item["probability"], reverse=True)
    return Prediction.objects.create(
        trained_model=model,
        owner=owner,
        input_data=json_safe(values),
        output=json_safe({"prediction": row[PREDICTION], "probabilities": probabilities}),
    )


def create_batch(
    owner: AbstractBaseUser, model: TrainedModel, upload: UploadedFile
) -> BatchPrediction:
    """Store an uploaded CSV. The caller queues the prediction."""
    return BatchPrediction.objects.create(
        trained_model=model, owner=owner, input_file=upload, original_name=upload.name[-255:]
    )


def run_batch(batch: BatchPrediction) -> None:
    """Predict every row and save a copy of the file with the result columns."""
    frame = read_table(batch.input_file.path)
    result = predict_frame(batch.trained_model, frame)
    result.columns = _free_names(list(result.columns), set(frame.columns))
    # convert_dtypes writes whole numbers as 2001, not 2001.0, when a column has gaps.
    output = pd.concat([frame.convert_dtypes(), result], axis=1)
    content = output.to_csv(index=False).encode("utf-8")
    batch.output_file.save("predictions.csv", ContentFile(content), save=False)
    batch.row_count = len(output)
    batch.save(update_fields=["output_file", "row_count"])
    logger.info("Batch %s: predicted %s rows", batch.pk, batch.row_count)


def _free_names(names: list[str], taken: set[str]) -> list[str]:
    """Avoid overwriting an uploaded column that is already called ``prediction``."""
    result = []
    for name in names:
        candidate, suffix = name, 2
        while candidate in taken:
            candidate = f"{name}_{suffix}"
            suffix += 1
        result.append(candidate)
    return result
