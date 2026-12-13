"""Views of the forecasting app."""

from typing import Any

from django.contrib import messages
from django.contrib.auth.mixins import LoginRequiredMixin
from django.db.models import QuerySet
from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect
from django.urls import reverse_lazy
from django.views import View
from django.views.generic import CreateView, DeleteView, DetailView, ListView
from django.views.generic.detail import SingleObjectMixin

from apps.core.charts import render_figures
from apps.core.files import safe_filename
from apps.core.jobs import enqueue
from apps.core.mixins import AutoRefreshMixin, OwnedQuerysetMixin
from apps.datasets.models import Dataset

from .charts import forecast_figure, holdout_figure
from .forms import ForecastForm
from .models import Forecast, ForecastMethod
from .services import forecast_csv, forecast_rows
from .tasks import forecast_task


class OwnedForecastMixin(OwnedQuerysetMixin):
    """Limit views to the user's forecasts."""

    model = Forecast

    def get_queryset(self) -> QuerySet[Forecast]:
        """Load the dataset with the forecast."""
        return super().get_queryset().select_related("dataset")


class ForecastListView(OwnedForecastMixin, ListView):
    """All forecasts of the user."""

    paginate_by = 25
    template_name = "forecasting/list.html"


class ForecastCreateView(LoginRequiredMixin, CreateView):
    """Create a forecast from a dataset."""

    form_class = ForecastForm
    template_name = "forecasting/create.html"
    dataset: Dataset

    def dispatch(self, request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        """Load the dataset, or answer 404 when it belongs to someone else."""
        if not request.user.is_authenticated:
            return self.handle_no_permission()
        self.dataset = get_object_or_404(Dataset, pk=kwargs["dataset_pk"], owner=request.user)
        if not self.dataset.is_completed:
            messages.warning(request, "This dataset is not ready for forecasting.")
            return redirect(self.dataset)
        return super().dispatch(request, *args, **kwargs)

    def get_form_kwargs(self) -> dict[str, Any]:
        """Pass the dataset to the form."""
        return {**super().get_form_kwargs(), "dataset": self.dataset}

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add the dataset."""
        return super().get_context_data(dataset=self.dataset, **kwargs)

    def form_valid(self, form: ForecastForm) -> HttpResponse:
        """Store the forecast, queue it and show its page."""
        form.instance.owner = self.request.user
        form.instance.dataset = self.dataset
        forecast = form.save()
        enqueue(forecast_task, forecast)
        return redirect(forecast)


class ForecastDetailView(OwnedForecastMixin, AutoRefreshMixin, DetailView):
    """Status, charts and values of a forecast."""

    template_name = "forecasting/detail.html"

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add the results once they exist."""
        context = super().get_context_data(**kwargs)
        forecast = self.object
        if not forecast.is_completed:
            return context
        result = forecast.result
        metrics = sorted(result["metrics"].items(), key=lambda item: item[1]["mae"])
        context.update(
            charts=render_figures(
                {
                    "forecast": forecast_figure(result, forecast.value_column),
                    "holdout": holdout_figure(result, forecast.value_column),
                }
            ),
            metrics=[
                {
                    "label": ForecastMethod(name).label,
                    "mae": values["mae"],
                    "mape": values["mape"],
                    "is_best": name == result["best_method"],
                    "is_used": name == result["method"],
                }
                for name, values in metrics
            ],
            rows=forecast_rows(forecast),
            holdout_length=len(result["holdout"]["dates"]),
        )
        return context


class ForecastDownloadView(OwnedForecastMixin, SingleObjectMixin, View):
    """Download the forecast as CSV."""

    def get(self, request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        """Send the file, or go back when the forecast is not finished."""
        forecast = self.get_object()
        if not forecast.is_completed:
            messages.warning(request, "This forecast is not finished.")
            return redirect(forecast)
        response = HttpResponse(forecast_csv(forecast), content_type="text/csv; charset=utf-8")
        filename = safe_filename(f"{forecast.value_column}_forecast", "csv")
        response["Content-Disposition"] = f'attachment; filename="{filename}"'
        return response


class ForecastDeleteView(OwnedForecastMixin, DeleteView):
    """Delete a forecast."""

    template_name = "core/confirm_delete.html"
    success_url = reverse_lazy("forecasting:list")

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add the warning."""
        return super().get_context_data(
            warning="This cannot be undone.",
            cancel_url=self.object.get_absolute_url(),
            **kwargs,
        )
