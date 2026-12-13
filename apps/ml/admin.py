"""Admin registration."""

from django.contrib import admin

from .models import TrainedModel, TrainingJob


@admin.register(TrainingJob)
class TrainingJobAdmin(admin.ModelAdmin):
    """Admin for training jobs."""

    list_display = ("target_column", "dataset", "owner", "problem_type", "status", "created_at")
    list_filter = ("status", "problem_type")
    search_fields = ("target_column", "dataset__name", "owner__username")


@admin.register(TrainedModel)
class TrainedModelAdmin(admin.ModelAdmin):
    """Admin for trained models."""

    list_display = ("name", "algorithm", "job", "is_best", "is_active", "created_at")
    list_filter = ("algorithm", "is_best", "is_active")
    search_fields = ("name", "job__owner__username")
