"""Helpers for private files stored under MEDIA_ROOT."""

import logging
import re
import uuid
from pathlib import Path

from django.db import models, transaction
from django.db.models.fields.files import FieldFile
from django.http import FileResponse, Http404

logger = logging.getLogger(__name__)


def private_path(folder: str, owner_id: int, filename: str) -> str:
    """Return a unique storage path that keeps only the original extension."""
    extension = Path(filename).suffix.lower()
    return f"{folder}/{owner_id}/{uuid.uuid4().hex}{extension}"


def delete_stored_files(instance: models.Model, *field_names: str) -> None:
    """Delete the files of a removed row once the transaction has committed."""
    for field_name in field_names:
        stored = getattr(instance, field_name)
        if not stored:
            continue

        def remove(storage=stored.storage, name=stored.name) -> None:
            try:
                storage.delete(name)
            except OSError:
                logger.warning("Could not delete stored file %s", name, exc_info=True)

        transaction.on_commit(remove)


def safe_filename(text: str, extension: str) -> str:
    """Build a readable download name from free text."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")[:80] or "download"
    return f"{stem}.{extension}"


def download_response(stored: FieldFile, filename: str) -> FileResponse:
    """Stream a stored file as an attachment, or answer 404 when it is missing."""
    if not stored:
        raise Http404("This file is not available.")
    try:
        handle = stored.open("rb")
    except FileNotFoundError as error:
        raise Http404("This file is not available.") from error
    return FileResponse(handle, as_attachment=True, filename=filename)
