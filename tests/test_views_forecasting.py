"""Forecast pages."""

from django.urls import reverse

from apps.forecasting.models import Forecast


def test_create_forecast(owner_client, make_dataset, sales):
    dataset = make_dataset(sales)
    url = reverse("forecasting:create", args=[dataset.pk])
    form = owner_client.get(url).context["form"]
    assert form.fields["date_column"].choices == [("month", "month")]
    assert form.fields["value_column"].choices == [("sales", "sales")]

    data = {"date_column": "month", "value_column": "sales", "horizon": 12, "method": "auto"}
    response = owner_client.post(url, data)
    forecast = Forecast.objects.get()
    assert response.url == forecast.get_absolute_url()
    assert forecast.is_completed, forecast.error_message
    assert forecast.method in {"holt_winters", "sarima"}
    page = owner_client.get(response.url)
    assert len(page.context["metrics"]) == 3
    assert len(page.context["rows"]) == 12
    assert "95% interval" in page.content.decode()


def test_invalid_horizon_is_rejected(owner_client, make_dataset, sales):
    url = reverse("forecasting:create", args=[make_dataset(sales).pk])
    data = {"date_column": "month", "value_column": "sales", "horizon": 0, "method": "auto"}
    assert "horizon" in owner_client.post(url, data).context["form"].errors


def test_dataset_without_dates(owner_client, make_dataset, houses):
    dataset = make_dataset(houses.head(40).drop(columns="listed_date"))
    html = owner_client.get(reverse("forecasting:create", args=[dataset.pk])).content.decode()
    assert "needs a date column" in html


def test_download_list_and_delete(owner_client, sales_forecast):
    download = owner_client.get(reverse("forecasting:download", args=[sales_forecast.pk]))
    assert download.content.decode().startswith("month,forecast,lower_95,upper_95\n2025-01-01,")
    assert "sales" in owner_client.get(reverse("forecasting:list")).content.decode()
    owner_client.post(reverse("forecasting:delete", args=[sales_forecast.pk]))
    assert not Forecast.objects.exists()


def test_forecasts_are_private(stranger_client, sales_forecast):
    for name in ("detail", "download", "delete"):
        url = reverse(f"forecasting:{name}", args=[sales_forecast.pk])
        assert stranger_client.get(url).status_code == 404
    url = reverse("forecasting:create", args=[sales_forecast.dataset.pk])
    assert stranger_client.get(url).status_code == 404
