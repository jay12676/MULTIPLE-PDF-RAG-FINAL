"""
Project names are used as folder names (data/indexes/<project_id>/), so they must never
be able to point outside that folder ("../../x", "/etc", "a/b") or contain odd characters.

Allowed: 1-64 characters, letters, digits, "-" and "_", starting with a letter or digit.
Every way in is checked: query parameters (middleware in main.py), the upload form, the
question body, and finally the index stores themselves when they build a path.
"""
import os
import re

from app.config import settings

_VALID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

RULE = ("Invalid project name: use 1-64 letters, digits, '-' or '_', "
        "starting with a letter or digit.")


class InvalidProjectId(ValueError):
    """Raised for a project name that is not allowed."""


def is_valid_project_id(project_id) -> bool:
    return isinstance(project_id, str) and bool(_VALID.fullmatch(project_id))


def check_project_id(project_id) -> str:
    if not is_valid_project_id(project_id):
        raise InvalidProjectId(RULE)
    return project_id


def project_index_dir(project_id) -> str:
    """The project's index folder, guaranteed to lie inside settings.INDEX_DIR."""
    check_project_id(project_id)
    base = os.path.realpath(settings.INDEX_DIR)
    path = os.path.realpath(os.path.join(base, project_id))
    if os.path.dirname(path) != base:            # belt and braces (e.g. a symlink)
        raise InvalidProjectId(RULE)
    return path
