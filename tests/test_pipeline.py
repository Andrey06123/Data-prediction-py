"""Preprocessing pipeline."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from apps.datasets.io import clean_frame
from apps.ml.pipeline import DatePartsTransformer, build_pipeline, build_preprocessor
from apps.ml.schema import build_schema, prepare_features


def example() -> tuple[pd.DataFrame, list[dict]]:
    frame = clean_frame(
        pd.DataFrame(
            {
                "area": [10.0, 20.0, None, 60.0],
                "city": ["Sofia", "Varna", None, "Sofia"],
                "listed": ["2024-01-15", "2023-06-30", "2022-12-01", None],
            }
        )
    )
    schema = build_schema(frame)
    return prepare_features(frame, schema), schema


def test_date_parts():
    dates = pd.DataFrame({"day": pd.to_datetime(["2024-01-15", None])})
    parts = DatePartsTransformer().fit_transform(dates)
    assert parts[0].tolist() == [2024, 1, 15]
    assert np.isnan(parts[1]).all()


def test_preprocessor_imputes_encodes_and_names_outputs():
    features, schema = example()
    preprocessor = build_preprocessor(schema)
    matrix = preprocessor.fit_transform(features)
    # 1 number, 3 date parts and the categories Sofia, Varna and missing.
    assert matrix.shape == (4, 7)
    assert np.isfinite(matrix.astype(float)).all()
    names = preprocessor.get_feature_names_out()
    assert "datetime__listed_month" in names
    assert "categorical__city_missing" in names


def test_preprocessing_learns_from_training_rows_only():
    features, schema = example()
    pipeline = build_pipeline(Ridge(), schema).fit(features.iloc[:2], [1.0, 2.0])
    numeric = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    assert numeric.named_steps["impute"].statistics_.tolist() == [15.0]
    before = pipeline.named_steps["preprocess"].transform(features.iloc[:2])
    pipeline.predict(features.iloc[2:])
    after = pipeline.named_steps["preprocess"].transform(features.iloc[:2])
    np.testing.assert_allclose(before.astype(float), after.astype(float))


def test_unseen_category_does_not_fail():
    features, schema = example()
    pipeline = build_pipeline(Ridge(), schema).fit(features, [1.0, 2.0, 3.0, 4.0])
    new = features.iloc[:1].assign(city="Burgas")
    assert np.isfinite(pipeline.predict(new)).all()
