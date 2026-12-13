"""Test settings: fast hashing, eager Celery and SQLite unless TEST_DATABASE_URL is set."""

import os
import tempfile
from pathlib import Path

from .base import *  # noqa: F403
from .base import MIDDLEWARE as BASE_MIDDLEWARE
from .base import env

DEBUG = False
SECRET_KEY = "test-only-key"
ALLOWED_HOSTS = ["testserver", "localhost"]

# Only a real environment variable counts here, so a local .env file can never
# point the tests at the development database by accident.
DATABASES = {
    "default": env.db_url_config(os.environ.get("TEST_DATABASE_URL", "sqlite://:memory:"))
}

# Tests need no static files, so WhiteNoise would only warn about the missing folder.
MIDDLEWARE = [name for name in BASE_MIDDLEWARE if not name.startswith("whitenoise.")]

CELERY_TASK_ALWAYS_EAGER = True
CELERY_TASK_EAGER_PROPAGATES = True
CELERY_BROKER_URL = "memory://"

PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
MEDIA_ROOT = Path(tempfile.gettempdir()) / "predictlab-tests"
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
}
ML_N_JOBS = 1
