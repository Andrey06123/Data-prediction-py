"""Forecast form."""

from typing import Any

from django import forms

from apps.datasets.models import Dataset

from .models import Forecast


class ForecastForm(forms.ModelForm):
    """Choose the columns, horizon and method."""

    date_column = forms.ChoiceField()
    value_column = forms.ChoiceField()

    class Meta:
        model = Forecast
        fields = ["date_column", "value_column", "horizon", "method"]
        labels = {"horizon": "Number of periods to forecast"}
        help_texts = {"horizon": "Periods follow your data: 12 means 12 months for monthly data."}

    def __init__(self, *args: Any, dataset: Dataset, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        columns = list(dataset.columns.all())
        self.fields["date_column"].choices = [
            (column.name, column.name) for column in columns if column.is_datetime
        ]
        self.fields["value_column"].choices = [
            (column.name, column.name)
            for column in columns
            if column.is_numeric and not column.is_id_like
        ]

    @property
    def is_usable(self) -> bool:
        """Whether the dataset has both a date and a number column."""
        return bool(self.fields["date_column"].choices and self.fields["value_column"].choices)
