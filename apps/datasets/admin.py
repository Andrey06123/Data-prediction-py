"""Admin registration."""

from django.contrib import admin

from .models import ColumnProfile, Dataset


class ColumnProfileInline(admin.TabularInline):
    """Columns listed on the dataset page."""

    model = ColumnProfile
    extra = 0


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    """Admin for datasets."""

    list_display = ("name", "owner", "status", "row_count", "column_count", "created_at")
    list_filter = ("status",)
    search_fields = ("name", "owner__username")
    inlines = [ColumnProfileInline]
