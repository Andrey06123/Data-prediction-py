"""Forms generated from the input schema of a model."""

import tempfile
from pathlib import Path
from typing import Any

from django import forms
from django.core.files.uploadedfile import UploadedFile

from apps.core.exceptions import UserFacingError
from apps.core.formatting import format_number
from apps.datasets.forms import validate_table_upload
from apps.datasets.io import read_table
from apps.ml.schema import check_columns


class SinglePredictionForm(forms.Form):
    """One input per feature column.

    A field may stay empty only when the training data had gaps in that column
    too, because then the pipeline learned how to fill them.
    """

    def __init__(self, *args: Any, schema: list[dict[str, Any]], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.schema = schema
        for index, spec in enumerate(schema):
            # Column names can contain anything, so fields are numbered instead.
            field = _build_field(spec)
            field.label = spec["name"]
            field.required = not spec["nullable"]
            self.fields[f"feature_{index}"] = field

    def clean(self) -> dict[str, Any]:
        """Require at least one value."""
        cleaned = super().clean()
        if not self.errors and all(value in (None, "") for value in cleaned.values()):
            raise forms.ValidationError("Fill in at least one value.")
        return cleaned

    def feature_values(self) -> dict[str, Any]:
        """Return the cleaned values by column name, with ``None`` for empty fields."""
        values = {}
        for index, spec in enumerate(self.schema):
            value = self.cleaned_data[f"feature_{index}"]
            values[spec["name"]] = None if value == "" else value
        return values


def _build_field(spec: dict[str, Any]) -> forms.Field:
    """Create the input that fits the column type."""
    if spec["kind"] == "numeric":
        return forms.FloatField(
            widget=forms.NumberInput(attrs={"step": "any"}), help_text=_range_hint(spec)
        )
    if spec["kind"] == "datetime":
        hint = ""
        if spec.get("minimum"):
            hint = f"Training data: {spec['minimum']} to {spec['maximum']}."
        return forms.DateField(widget=forms.DateInput(attrs={"type": "date"}), help_text=hint)
    if not spec["choices"] or spec.get("has_more_choices"):
        return forms.CharField(max_length=500)
    blank = "Unknown" if spec["nullable"] else "Choose a value"
    return forms.ChoiceField(choices=[("", blank), *((value, value) for value in spec["choices"])])


def _range_hint(spec: dict[str, Any]) -> str:
    """Show what values the model has seen."""
    if spec.get("minimum") is None:
        return ""
    if spec["is_integer"]:
        # No thousands separators: years would look odd.
        low, high, typical = (f"{spec[key]:.0f}" for key in ("minimum", "maximum", "typical"))
    else:
        low, high, typical = (format_number(spec[key]) for key in ("minimum", "maximum", "typical"))
    return f"Training data: {low} to {high}, typically {typical}."


class BatchPredictionForm(forms.Form):
    """Upload a CSV file with the same columns as the training data."""

    file = forms.FileField(
        label="CSV file",
        help_text="Up to 50 MB. Write dates as YYYY-MM-DD.",
        widget=forms.ClearableFileInput(attrs={"accept": ".csv"}),
    )

    def __init__(self, *args: Any, schema: list[dict[str, Any]], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.schema = schema
        self.extra_columns: list[str] = []

    def clean_file(self) -> UploadedFile:
        """Compare the header with the training columns."""
        upload = validate_table_upload(self.cleaned_data["file"], (".csv",))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "upload.csv"
            with path.open("wb") as handle:
                for chunk in upload.chunks():
                    handle.write(chunk)
            try:
                columns = read_table(path, header_only=True).columns
            except UserFacingError as error:
                raise forms.ValidationError(str(error)) from error
        upload.seek(0)
        check = check_columns(columns, self.schema)
        if check.missing:
            raise forms.ValidationError(
                f"These columns are missing from the file: {', '.join(check.missing)}."
            )
        self.extra_columns = check.extra
        return upload
