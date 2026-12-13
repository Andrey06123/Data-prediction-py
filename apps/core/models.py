"""Abstract models shared by the other apps."""

from django.db import models


class JobStatus(models.TextChoices):
    """Life cycle of anything that a Celery task processes."""

    PENDING = "pending", "Pending"
    RUNNING = "running", "Running"
    COMPLETED = "completed", "Completed"
    FAILED = "failed", "Failed"


class BackgroundJob(models.Model):
    """Status fields of a row that is processed in the background."""

    status = models.CharField(
        max_length=10, choices=JobStatus.choices, default=JobStatus.PENDING, db_index=True
    )
    error_message = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        abstract = True

    @property
    def is_in_progress(self) -> bool:
        """Whether the job is still waiting or running."""
        return self.status in {JobStatus.PENDING, JobStatus.RUNNING}

    @property
    def is_completed(self) -> bool:
        """Whether the job finished successfully."""
        return self.status == JobStatus.COMPLETED

    @property
    def is_failed(self) -> bool:
        """Whether the job stopped with an error."""
        return self.status == JobStatus.FAILED
