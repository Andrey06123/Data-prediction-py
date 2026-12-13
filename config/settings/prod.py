"""Production settings. Secrets and hosts must come from the environment."""

from django.core.exceptions import ImproperlyConfigured

from .base import *  # noqa: F403
from .base import ALLOWED_HOSTS as CONFIGURED_HOSTS
from .base import SECRET_KEY, env

if not SECRET_KEY:
    raise ImproperlyConfigured("SECRET_KEY must be set when using config.settings.prod.")
if not CONFIGURED_HOSTS:
    raise ImproperlyConfigured("ALLOWED_HOSTS must be set when using config.settings.prod.")

DEBUG = False
# The container health check calls the app through localhost.
ALLOWED_HOSTS = [*CONFIGURED_HOSTS, "localhost", "127.0.0.1"]

USE_HTTPS = env.bool("USE_HTTPS", default=True)
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SECURE_SSL_REDIRECT = USE_HTTPS
SECURE_REDIRECT_EXEMPT = [r"^healthz/$"]
SESSION_COOKIE_SECURE = USE_HTTPS
CSRF_COOKIE_SECURE = USE_HTTPS
SECURE_HSTS_SECONDS = 60 * 60 * 24 * 30 if USE_HTTPS else 0
SECURE_REFERRER_POLICY = "same-origin"
