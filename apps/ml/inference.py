"""Predictions with a stored model."""

import numpy as np
import pandas as pd

from .models import ProblemType, TrainedModel
from .schema import prepare_features, validate_frame
from .services import load_bundle

PREDICTION = "prediction"
PROBABILITY_PREFIX = "probability_"


def predict_frame(model: TrainedModel, frame: pd.DataFrame) -> pd.DataFrame:
    """Predict every row of ``frame``.

    Returns a ``prediction`` column and, for classification, one
    ``probability_<class>`` column per class. Raises ``UserFacingError`` when the
    rows do not match the training schema.
    """
    validate_frame(frame, model.schema)
    bundle = load_bundle(model)
    features = prepare_features(frame, model.schema)
    pipeline = bundle["pipeline"]
    if bundle["problem_type"] == ProblemType.REGRESSION:
        values = np.asarray(pipeline.predict(features), dtype=float)
        return pd.DataFrame({PREDICTION: values}, index=frame.index)

    classes = bundle["classes"]
    probabilities = np.asarray(pipeline.predict_proba(features), dtype=float)
    numbers = np.asarray(pipeline.predict(features), dtype=int)
    result = pd.DataFrame(
        probabilities,
        columns=[f"{PROBABILITY_PREFIX}{label}" for label in classes],
        index=frame.index,
    )
    result.insert(0, PREDICTION, [classes[number] for number in numbers])
    return result
