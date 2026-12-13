"""Training wizard, results and model management."""

import io

import joblib
import pytest
from django.urls import reverse

from apps.ml.models import TrainedModel, TrainingJob

OPTIONS = {"problem_type": "regression", "test_size": "0.25", "random_seed": "7"}


def step(name: str, dataset) -> str:
    return reverse(f"ml:wizard_{name}", args=[dataset.pk])


def test_wizard_from_start_to_results(owner_client, make_dataset, houses, fast_algorithms):
    dataset = make_dataset(houses.head(200))
    start = owner_client.post(reverse("ml:wizard_start"), {"dataset": dataset.pk})
    assert start.url == step("target", dataset)

    page = owner_client.get(step("target", dataset))
    names = [value for value, _ in page.context["form"].fields["target"].choices]
    assert "price" in names
    assert not {"house_id", "listed_date"} & set(names)
    response = owner_client.post(step("target", dataset), {"target": "price"})
    assert response.url == step("features", dataset)

    page = owner_client.get(step("features", dataset))
    suggested = page.context["form"].initial["features"]
    assert "house_id" not in suggested
    assert "area_sqm" in suggested
    response = owner_client.post(
        step("features", dataset), {"features": ["area_sqm", "location", "listed_date"]}
    )
    assert response.url == step("options", dataset)

    page = owner_client.get(step("options", dataset))
    assert page.context["form"].initial["problem_type"] == "regression"
    response = owner_client.post(step("options", dataset), OPTIONS)
    job = TrainingJob.objects.get()
    assert response.url == job.get_absolute_url()
    assert job.is_completed, job.error_message
    assert job.feature_columns == ["area_sqm", "location", "listed_date"]
    assert (job.test_size, job.random_seed) == (0.25, 7)

    results = owner_client.get(job.get_absolute_url())
    html = results.content.decode()
    assert len(results.context["leaderboard"]) == 2
    assert "The best model is" in html
    assert set(results.context["charts"]) == {"predicted", "residuals", "importance"}
    assert "http-equiv" not in html


def test_wizard_steps_cannot_be_skipped(owner_client, make_dataset, houses):
    dataset = make_dataset(houses.head(40))
    assert owner_client.get(step("features", dataset)).url == step("target", dataset)
    assert owner_client.get(step("options", dataset)).url == step("target", dataset)
    owner_client.post(step("target", dataset), {"target": "price"})
    assert owner_client.get(step("options", dataset)).url == step("features", dataset)


@pytest.mark.parametrize(
    ("target", "problem_type", "message"),
    [
        ("location", "regression", "only classification is possible"),
        ("price", "classification", "so choose regression"),
    ],
)
def test_impossible_problem_types_are_rejected(
    owner_client, make_dataset, houses, target, problem_type, message
):
    dataset = make_dataset(houses)
    owner_client.post(step("target", dataset), {"target": target})
    owner_client.post(step("features", dataset), {"features": ["area_sqm"]})
    response = owner_client.post(
        step("options", dataset), {**OPTIONS, "problem_type": problem_type}
    )
    assert message in response.context["form"].errors["problem_type"][0]
    assert not TrainingJob.objects.exists()


def test_wizard_hides_other_users_datasets(stranger_client, make_dataset, houses):
    dataset = make_dataset(houses.head(40))
    assert stranger_client.get(step("target", dataset)).status_code == 404
    response = stranger_client.post(reverse("ml:wizard_start"), {"dataset": dataset.pk})
    assert "dataset" in response.context["form"].errors


def test_running_job_refreshes_and_failed_job_explains(owner_client, house_model):
    job = house_model.job
    TrainingJob.objects.filter(pk=job.pk).update(status="running")
    assert '<meta http-equiv="refresh"' in owner_client.get(job.get_absolute_url()).content.decode()
    TrainingJob.objects.filter(pk=job.pk).update(status="failed", error_message="Too few rows.")
    assert "Too few rows." in owner_client.get(job.get_absolute_url()).content.decode()


def test_classification_results(owner_client, churn_model):
    response = owner_client.get(churn_model.job.get_absolute_url())
    assert {"confusion", "roc"} <= set(response.context["charts"])
    assert "ROC-AUC" in response.content.decode()


def test_model_list_and_detail(owner_client, house_model):
    assert house_model.name in owner_client.get(reverse("ml:models")).content.decode()
    html = owner_client.get(house_model.get_absolute_url()).content.decode()
    assert "Cross-validated RMSE" in html
    assert "Set as active" not in html


def test_rename_activate_and_delete(owner_client, house_model):
    owner_client.post(reverse("ml:rename", args=[house_model.pk]), {"name": "Sofia prices"})
    house_model.refresh_from_db()
    assert house_model.name == "Sofia prices"

    other = house_model.job.models.exclude(pk=house_model.pk).get()
    owner_client.post(reverse("ml:activate", args=[other.pk]))
    other.refresh_from_db()
    house_model.refresh_from_db()
    assert other.is_active
    assert not house_model.is_active
    assert owner_client.get(reverse("ml:activate", args=[other.pk])).status_code == 405

    owner_client.post(reverse("ml:delete", args=[house_model.pk]))
    assert list(TrainedModel.objects.all()) == [other]
    # The results page still works without its best model.
    assert owner_client.get(other.job.get_absolute_url()).status_code == 200


def test_downloads(owner_client, house_model):
    response = owner_client.get(reverse("ml:download", args=[house_model.pk]))
    assert response["Content-Disposition"].endswith('.joblib"')
    bundle = joblib.load(io.BytesIO(b"".join(response.streaming_content)))
    assert bundle["target"] == "price"
    card = owner_client.get(reverse("ml:card", args=[house_model.pk]))
    assert "## Metrics on the test rows" in card.content.decode()


def test_delete_job(owner_client, house_model):
    job = house_model.job
    response = owner_client.post(reverse("ml:job_delete", args=[job.pk]))
    assert response.url == job.dataset.get_absolute_url()
    assert not TrainedModel.objects.exists()


@pytest.mark.parametrize("name", ["model", "rename", "delete", "download", "card"])
def test_models_are_private(stranger_client, house_model, name):
    assert stranger_client.get(reverse(f"ml:{name}", args=[house_model.pk])).status_code == 404


def test_jobs_and_activation_are_private(stranger_client, house_model):
    assert stranger_client.get(house_model.job.get_absolute_url()).status_code == 404
    url = reverse("ml:activate", args=[house_model.pk])
    assert stranger_client.post(url).status_code == 404
