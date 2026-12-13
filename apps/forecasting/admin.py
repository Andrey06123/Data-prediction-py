"""Admin registration."""

from django.contrib import admin

from .models import Forecast


@admin.register(Forecast)
class ForecastAdmin(admin.ModelAdmin):
    """Admin for forecasts."""

    list_display = ("value_column", "dataset", "owner", "method", "horizon", "status")
    list_filter = ("status", "method")
    search_fields = ("dataset__name", "owner__username")
