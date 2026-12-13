"""Send one real job through Redis to the worker. Run with ``manage.py shell``."""

import time

from django.conf import settings
from django.contrib.auth.models import User
from django.core.files import File

from apps.core.jobs import enqueue
from apps.datasets.services import create_dataset
from apps.datasets.tasks import profile_dataset_task

with (settings.BASE_DIR / "sample_data" / "monthly_sales.csv").open("rb") as handle:
    demo = User.objects.get(username="demo")
    dataset = create_dataset(demo, "Queue check", File(handle, "a.csv"))
enqueue(profile_dataset_task, dataset)
for _ in range(60):
    dataset.refresh_from_db()
    if not dataset.is_in_progress:
        break
    time.sleep(1)
if not dataset.is_completed or dataset.row_count != 48:
    raise SystemExit(f"Job ended as {dataset.status}: {dataset.error_message}")
print("The worker processed the dataset.")
