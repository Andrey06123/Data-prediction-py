"""Remove stored files together with their dataset."""

from django.db.models.signals import post_delete
from django.dispatch import receiver

from apps.core.files import delete_stored_files

from .models import Dataset


@receiver(post_delete, sender=Dataset)
def remove_dataset_files(sender: type[Dataset], instance: Dataset, **kwargs: object) -> None:
    """Delete the upload and its Parquet copy."""
    delete_stored_files(instance, "file", "parquet_file")
