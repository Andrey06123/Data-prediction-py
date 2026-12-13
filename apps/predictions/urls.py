"""URLs of the predictions app."""

from django.urls import path

from . import views

app_name = "predictions"

urlpatterns = [
    path("", views.HistoryView.as_view(), name="history"),
    path("<int:pk>/", views.PredictionDetailView.as_view(), name="detail"),
    path("model/<int:pk>/", views.SinglePredictionView.as_view(), name="single"),
    path("model/<int:pk>/file/", views.BatchPredictionView.as_view(), name="batch"),
    path("files/<int:pk>/", views.BatchDetailView.as_view(), name="batch_detail"),
    path("files/<int:pk>/download/", views.BatchDownloadView.as_view(), name="batch_download"),
]
