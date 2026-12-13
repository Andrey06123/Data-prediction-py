"""Admin registration."""

from django.contrib import admin

from .models import BatchPrediction, Prediction


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    """Admin for single predictions."""

    list_display = ("trained_model", "owner", "created_at")
    search_fields = ("owner__username", "trained_model__name")


@admin.register(BatchPrediction)
class BatchPredictionAdmin(admin.ModelAdmin):
    """Admin for batch predictions."""

    list_display = ("original_name", "trained_model", "owner", "status", "row_count", "created_at")
    list_filter = ("status",)
    search_fields = ("original_name", "owner__username")
