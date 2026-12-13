"""View mixins that enforce ownership."""

from typing import Any

from django.contrib.auth.mixins import LoginRequiredMixin
from django.db.models import QuerySet


class OwnedQuerysetMixin(LoginRequiredMixin):
    """Limit a view to the current user's objects. Other users get a 404."""

    owner_field = "owner"

    def get_queryset(self) -> QuerySet[Any]:
        """Return only rows that belong to the logged-in user."""
        return super().get_queryset().filter(**{self.owner_field: self.request.user})


class AutoRefreshMixin:
    """Add a ``refresh_seconds`` context value while the object is still processing.

    The base template turns it into a ``<meta http-equiv="refresh">`` tag.
    """

    refresh_seconds = 3

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Expose the refresh interval to the template when it is needed."""
        context = super().get_context_data(**kwargs)
        if self.object.is_in_progress:
            context["refresh_seconds"] = self.refresh_seconds
        return context
