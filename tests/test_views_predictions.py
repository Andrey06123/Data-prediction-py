"""Single and batch predictions."""

import io

import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from apps.ml.models import TrainedModel
from apps.predictions.models import BatchPrediction, Prediction


def form_values(model: TrainedModel, row: pd.Series) -> dict[str, str]:
    """Build the POST data of the generated form from a sample row."""
    return {
        f"feature_{index}": "" if pd.isna(row[spec["name"]]) else str(row[spec["name"]])
        for index, spec in enumerate(model.schema)
    }


def post_file(client, model: TrainedModel, frame: pd.DataFrame):
    content = frame.to_csv(index=False).encode()
    return client.post(
        reverse("predictions:batch", args=[model.pk]),
        {"file": SimpleUploadedFile("new rows.csv", content)},
    )


def test_form_fields_follow_the_schema(owner_client, house_model):
    page = owner_client.get(reverse("predictions:single", args=[house_model.pk]))
    fields = {field.label: field for field in page.context["form"].fields.values()}
    assert list(fields) == [spec["name"] for spec in house_model.schema]
    assert fields["area_sqm"].widget.input_type == "number"
    assert fields["listed_date"].widget.input_type == "date"
    assert ("Suburb", "Suburb") in fields["location"].choices
    assert fields["area_sqm"].required
    assert not fields["year_built"].required


def test_single_regression_prediction(owner_client, house_model, houses):
    row = houses.iloc[300]
    url = reverse("predictions:single", args=[house_model.pk])
    response = owner_client.post(url, form_values(house_model, row))
    prediction = Prediction.objects.get()
    assert response.url == prediction.get_absolute_url()
    assert prediction.value == pytest.approx(row["price"], rel=0.6)
    assert prediction.input_data["location"] == row["location"]
    html = owner_client.get(response.url).content.decode()
    assert "Predicted price" in html
    assert "Probability of each class" not in html
    assert "price:" in owner_client.get(reverse("predictions:history")).content.decode()


def test_single_classification_shows_probabilities(owner_client, churn_model, churn):
    url = reverse("predictions:single", args=[churn_model.pk])
    response = owner_client.post(url, form_values(churn_model, churn.iloc[0]))
    prediction = Prediction.objects.get()
    probabilities = prediction.output["probabilities"]
    assert prediction.value == probabilities[0]["label"]
    assert {item["label"] for item in probabilities} == {"no", "yes"}
    assert sum(item["probability"] for item in probabilities) == pytest.approx(1)
    assert "Probability of each class" in owner_client.get(response.url).content.decode()


def test_single_prediction_validates_input(owner_client, house_model, houses):
    values = form_values(house_model, houses.iloc[0])
    values["feature_0"] = "large"
    location = [spec["name"] for spec in house_model.schema].index("location")
    values[f"feature_{location}"] = "Atlantis"
    url = reverse("predictions:single", args=[house_model.pk])
    errors = owner_client.post(url, values).context["form"].errors
    assert set(errors) == {"feature_0", f"feature_{location}"}
    assert not Prediction.objects.exists()


def test_batch_prediction(owner_client, churn_model, churn):
    rows = churn.tail(50)
    response = post_file(owner_client, churn_model, rows)
    batch = BatchPrediction.objects.get()
    assert response.url == batch.get_absolute_url()
    assert batch.is_completed, batch.error_message
    assert batch.row_count == 50
    page = owner_client.get(response.url).content.decode()
    assert "Download CSV" in page
    assert "churned" in page

    download = owner_client.get(reverse("predictions:batch_download", args=[batch.pk]))
    assert 'filename="new_rows_predictions.csv"' in download["Content-Disposition"]
    result = pd.read_csv(io.BytesIO(b"".join(download.streaming_content)))
    assert result["customer_id"].tolist() == rows["customer_id"].tolist()
    assert set(result["prediction"]) <= {"no", "yes"}
    total = result["probability_no"] + result["probability_yes"]
    assert total.to_numpy() == pytest.approx(1)


def test_batch_with_missing_columns_is_rejected(owner_client, house_model, houses):
    response = post_file(owner_client, house_model, houses.drop(columns=["location"]))
    assert "location" in response.context["form"].errors["file"][0]
    assert not BatchPrediction.objects.exists()


def test_batch_with_wrong_values_fails_with_an_explanation(owner_client, house_model, houses):
    broken = houses.head(5).astype({"area_sqm": object})
    broken.loc[0, "area_sqm"] = "huge"
    response = post_file(owner_client, house_model, broken)
    batch = BatchPrediction.objects.get()
    assert batch.is_failed
    assert "area_sqm" in owner_client.get(response.url).content.decode()
    url = reverse("predictions:batch_download", args=[batch.pk])
    assert owner_client.get(url).status_code == 404


def test_batch_keeps_an_existing_prediction_column(owner_client, house_model, houses):
    post_file(owner_client, house_model, houses.head(3).assign(prediction="mine"))
    result = pd.read_csv(BatchPrediction.objects.get().output_file.path)
    assert result["prediction"].tolist() == ["mine"] * 3
    assert result["prediction_2"].notna().all()


def test_predictions_are_private(stranger_client, owner_client, house_model, houses):
    owner_client.post(
        reverse("predictions:single", args=[house_model.pk]),
        form_values(house_model, houses.iloc[0]),
    )
    post_file(owner_client, house_model, houses.head(3))
    batch = BatchPrediction.objects.get()
    urls = [
        Prediction.objects.get().get_absolute_url(),
        batch.get_absolute_url(),
        reverse("predictions:batch_download", args=[batch.pk]),
        reverse("predictions:single", args=[house_model.pk]),
        reverse("predictions:batch", args=[house_model.pk]),
    ]
    assert [stranger_client.get(url).status_code for url in urls] == [404] * 5
    history = stranger_client.get(reverse("predictions:history"))
    assert not history.context["predictions"]
    assert not history.context["batches"]
