"""Uploading and exploring datasets."""

import io

import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from apps.core.models import JobStatus
from apps.datasets.models import Dataset

from .conftest import SAMPLE_DIR
from .factories import DatasetFactory


def upload(client, filename: str, content: bytes, **data):
    return client.post(
        reverse("datasets:upload"), {"file": SimpleUploadedFile(filename, content), **data}
    )


def test_upload_csv_profiles_the_columns(owner_client, user):
    content = (SAMPLE_DIR / "house_prices.csv").read_bytes()
    response = upload(owner_client, "house_prices.csv", content)
    dataset = Dataset.objects.get()
    assert response.url == dataset.get_absolute_url()
    assert dataset.owner == user
    assert dataset.name == "house_prices"
    assert dataset.status == JobStatus.COMPLETED
    assert (dataset.row_count, dataset.column_count) == (800, 11)
    assert dataset.columns.get(name="house_id").is_id_like


def test_upload_excel(owner_client):
    buffer = io.BytesIO()
    pd.DataFrame({"a": range(5), "b": list("vwxyz")}).to_excel(buffer, index=False)
    upload(owner_client, "table.xlsx", buffer.getvalue(), name="My table")
    dataset = Dataset.objects.get()
    assert dataset.name == "My table"
    assert dataset.row_count == 5


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("data.txt", b"a,b\n1,2\n"),
        ("data.xlsx", b"not a workbook"),
        ("data.csv", b"a,b\x00\x00\x01"),
    ],
)
def test_invalid_uploads_are_rejected(owner_client, name, content):
    response = upload(owner_client, name, content)
    assert "file" in response.context["form"].errors
    assert not Dataset.objects.exists()


def test_oversized_upload_is_rejected(owner_client, settings):
    settings.MAX_UPLOAD_SIZE = 10
    response = upload(owner_client, "data.csv", b"a,b\n1,2\n3,4\n5,6\n")
    assert "too large" in response.context["form"].errors["file"][0]


def test_file_without_rows_shows_the_error(owner_client):
    response = upload(owner_client, "empty.csv", b"a,b\n")
    page = owner_client.get(response.url)
    assert "no data rows" in page.content.decode()


def test_preview_is_paginated(owner_client, make_dataset, houses):
    dataset = make_dataset(houses.head(60))
    first = owner_client.get(dataset.get_absolute_url())
    assert len(first.context["rows"]) == 25
    assert "H0001" in first.content.decode()
    last = owner_client.get(dataset.get_absolute_url(), {"page": 3})
    assert len(last.context["rows"]) == 10


def test_columns_section(owner_client, make_dataset, houses):
    url = make_dataset(houses).get_absolute_url()
    html = owner_client.get(url, {"section": "columns"}).content.decode()
    assert "Identifier, left out of models by default" in html


def test_charts_section_uses_the_chosen_target(owner_client, make_dataset, houses):
    url = make_dataset(houses).get_absolute_url()
    response = owner_client.get(url, {"section": "charts", "target": "area_sqm"})
    assert set(response.context["charts"]) == {"distributions", "correlation"}
    html = response.content.decode()
    assert "Correlation with area_sqm" in html
    assert html.count("cdn.plot.ly") == 1


def test_charts_section_without_number_columns(owner_client, make_dataset):
    frame = pd.DataFrame({"city": ["Sofia", "Varna", "Burgas"] * 10})
    url = make_dataset(frame).get_absolute_url()
    response = owner_client.get(url, {"section": "charts"})
    assert "At least two number columns" in response.content.decode()


def test_page_refreshes_while_processing(owner_client, user):
    dataset = DatasetFactory(owner=user)
    html = owner_client.get(dataset.get_absolute_url()).content.decode()
    assert '<meta http-equiv="refresh"' in html


def test_other_users_cannot_open_or_delete(stranger_client, make_dataset, houses):
    dataset = make_dataset(houses.head(40))
    assert stranger_client.get(dataset.get_absolute_url()).status_code == 404
    assert stranger_client.post(reverse("datasets:delete", args=[dataset.pk])).status_code == 404
    assert Dataset.objects.filter(pk=dataset.pk).exists()
    assert list(stranger_client.get(reverse("datasets:list")).context["dataset_list"]) == []


def test_owner_can_delete(owner_client, make_dataset, houses):
    dataset = make_dataset(houses.head(40))
    url = reverse("datasets:delete", args=[dataset.pk])
    assert "cannot be undone" in owner_client.get(url).content.decode()
    assert owner_client.post(url).url == reverse("datasets:list")
    assert not Dataset.objects.exists()
