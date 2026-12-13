"""Settings for local development and the default Docker Compose setup."""

from .base import *  # noqa: F403
from .base import ALLOWED_HOSTS as CONFIGURED_HOSTS
from .base import SECRET_KEY as CONFIGURED_SECRET_KEY

DEBUG = True
SECRET_KEY = CONFIGURED_SECRET_KEY or "dev-only-key-never-use-this-in-production"
ALLOWED_HOSTS = CONFIGURED_HOSTS or ["localhost", "127.0.0.1", "[::1]"]
WHITENOISE_USE_FINDERS = True
