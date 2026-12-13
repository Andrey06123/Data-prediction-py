"""Root URL configuration."""

from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("", include("apps.core.urls")),
    path("accounts/", include("apps.accounts.urls")),
    path("datasets/", include("apps.datasets.urls")),
    path("models/", include("apps.ml.urls")),
    path("predictions/", include("apps.predictions.urls")),
    path("forecasts/", include("apps.forecasting.urls")),
    path("admin/", admin.site.urls),
]
