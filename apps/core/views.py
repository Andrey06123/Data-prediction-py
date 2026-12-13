"""Home page and health check."""

from typing import Any

from django.http import HttpRequest, HttpResponse
from django.views import View
from django.views.generic import TemplateView

from apps.datasets.models import Dataset
from apps.forecasting.models import Forecast
from apps.ml.models import TrainedModel, TrainingJob
from apps.predictions.models import Prediction


class HomeView(TemplateView):
    """Landing page for visitors, dashboard for logged-in users."""

    def get_template_names(self) -> list[str]:
        """Pick the page for the current visitor."""
        if self.request.user.is_authenticated:
            return ["core/dashboard.html"]
        return ["core/landing.html"]

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add counts and recent activity for logged-in users."""
        context = super().get_context_data(**kwargs)
        user = self.request.user
        if not user.is_authenticated:
            return context
        datasets = Dataset.objects.filter(owner=user)
        jobs = TrainingJob.objects.filter(owner=user).select_related("dataset")
        models = TrainedModel.objects.filter(job__owner=user)
        predictions = Prediction.objects.filter(owner=user)
        forecasts = Forecast.objects.filter(owner=user)
        context.update(
            counts=[
                ("Datasets", datasets.count(), "datasets:list"),
                ("Trained models", models.count(), "ml:models"),
                ("Predictions", predictions.count(), "predictions:history"),
                ("Forecasts", forecasts.count(), "forecasting:list"),
            ],
            recent_datasets=datasets[:5],
            recent_jobs=jobs[:5],
        )
        return context


class HealthView(View):
    """Answer container health checks."""

    def get(self, request: HttpRequest) -> HttpResponse:
        """Return a plain 200 response."""
        return HttpResponse("ok", content_type="text/plain")
