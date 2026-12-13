"""Remove stored files together with their batch."""

from django.db.models.signals import post_delete
from django.dispatch import receiver

from apps.core.files import delete_stored_files

from .models import BatchPrediction


@receiver(post_delete, sender=BatchPrediction)
def remove_batch_files(
    sender: type[BatchPrediction], instance: BatchPrediction, **kwargs: object
) -> None:
    """Delete the uploaded file and the result."""
    delete_stored_files(instance, "input_file", "output_file")
