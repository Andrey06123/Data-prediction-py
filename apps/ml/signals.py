"""Remove stored files together with their model."""

from django.db.models.signals import post_delete
from django.dispatch import receiver

from apps.core.files import delete_stored_files

from .models import TrainedModel


@receiver(post_delete, sender=TrainedModel)
def remove_model_file(
    sender: type[TrainedModel], instance: TrainedModel, **kwargs: object
) -> None:
    """Delete the joblib file."""
    delete_stored_files(instance, "model_file")
