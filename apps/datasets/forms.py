"""Upload form and the filters of the dataset page."""

import zipfile
from pathlib import Path

from django import forms
from django.conf import settings
from django.core.files.uploadedfile import UploadedFile

from .models import Dataset


def validate_table_upload(upload: UploadedFile, extensions: tuple[str, ...]) -> UploadedFile:
    """Check size, extension and the first bytes of an uploaded table."""
    extension = Path(upload.name).suffix.lower()
    if extension not in extensions:
        raise forms.ValidationError(f"Unsupported file type. Allowed: {', '.join(extensions)}.")
    if upload.size > settings.MAX_UPLOAD_SIZE:
        limit = settings.MAX_UPLOAD_SIZE // (1024 * 1024)
        raise forms.ValidationError(f"The file is too large. The limit is {limit} MB.")
    if extension == ".xlsx":
        _validate_excel(upload)
    else:
        start = upload.read(4096)
        is_utf16 = start[:2] in (b"\xff\xfe", b"\xfe\xff")
        if b"\x00" in start and not is_utf16:
            raise forms.ValidationError("This does not look like a CSV text file.")
    upload.seek(0)
    return upload


def _validate_excel(upload: UploadedFile) -> None:
    """Reject broken workbooks and archives that expand to an extreme size."""
    try:
        with zipfile.ZipFile(upload) as archive:
            size = sum(entry.file_size for entry in archive.infolist())
            names = archive.namelist()
    except zipfile.BadZipFile as error:
        raise forms.ValidationError("This is not a valid Excel (.xlsx) file.") from error
    if "[Content_Types].xml" not in names:
        raise forms.ValidationError("This is not a valid Excel (.xlsx) file.")
    if size > settings.MAX_UNCOMPRESSED_EXCEL_SIZE:
        raise forms.ValidationError("This Excel file is too large once unpacked.")


class DatasetUploadForm(forms.Form):
    """Upload a CSV or Excel file."""

    name = forms.CharField(
        max_length=Dataset._meta.get_field("name").max_length,
        required=False,
        help_text="Leave empty to use the file name.",
    )
    file = forms.FileField(
        label="CSV or Excel file",
        help_text="Up to 50 MB, with column names in the first row. Excel: first sheet only.",
        widget=forms.ClearableFileInput(attrs={"accept": ".csv,.xlsx"}),
    )

    def clean_file(self) -> UploadedFile:
        """Validate the uploaded table."""
        return validate_table_upload(self.cleaned_data["file"], (".csv", ".xlsx"))


class CorrelationTargetForm(forms.Form):
    """Choose the column that the correlation heatmap focuses on."""

    target = forms.ChoiceField(label="Target column")

    def __init__(self, *args: object, columns: list[str], **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.fields["target"].choices = [(name, name) for name in columns]
