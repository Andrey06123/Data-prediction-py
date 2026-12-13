"""Creating, profiling and loading datasets."""

import io
import logging
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.contrib.auth.models import AbstractBaseUser
from django.core.files.base import ContentFile, File
from django.db import transaction

from apps.core.exceptions import UserFacingError

from .io import clean_frame, read_table
from .models import ColumnProfile, Dataset
from .profiling import profile_frame

logger = logging.getLogger(__name__)


def create_dataset(owner: AbstractBaseUser, name: str, upload: File) -> Dataset:
    """Store an upload. The caller decides when to profile it."""
    return Dataset.objects.create(
        owner=owner, name=name.strip() or Path(upload.name).stem[:150], file=upload
    )


def profile_dataset(dataset: Dataset) -> None:
    """Read the upload, save a cleaned Parquet copy and describe every column."""
    frame = clean_frame(read_table(dataset.file.path))
    if frame.empty:
        raise UserFacingError("The file has no data rows below the column names.")
    if len(frame.columns) > settings.MAX_DATASET_COLUMNS:
        raise UserFacingError(
            f"The file has {len(frame.columns)} columns. "
            f"The limit is {settings.MAX_DATASET_COLUMNS}."
        )

    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    with transaction.atomic():
        dataset.parquet_file.save("data.parquet", ContentFile(buffer.getvalue()), save=False)
        dataset.row_count, dataset.column_count = frame.shape
        dataset.save(update_fields=["parquet_file", "row_count", "column_count"])
        dataset.columns.all().delete()
        ColumnProfile.objects.bulk_create(
            ColumnProfile(dataset=dataset, position=position, **vars(stats))
            for position, stats in enumerate(profile_frame(frame))
        )
    logger.info("Profiled dataset %s: %s rows, %s columns", dataset.pk, *frame.shape)


def load_frame(dataset: Dataset) -> pd.DataFrame:
    """Load the cleaned copy of a dataset."""
    if not dataset.parquet_file:
        raise UserFacingError("This dataset has not been processed yet.")
    with dataset.parquet_file.open("rb") as handle:
        return pd.read_parquet(handle)
