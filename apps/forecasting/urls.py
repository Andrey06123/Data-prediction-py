"""URLs of the forecasting app."""

from django.urls import path

from . import views

app_name = "forecasting"

urlpatterns = [
    path("", views.ForecastListView.as_view(), name="list"),
    path("new/<int:dataset_pk>/", views.ForecastCreateView.as_view(), name="create"),
    path("<int:pk>/", views.ForecastDetailView.as_view(), name="detail"),
    path("<int:pk>/download/", views.ForecastDownloadView.as_view(), name="download"),
    path("<int:pk>/delete/", views.ForecastDeleteView.as_view(), name="delete"),
]
