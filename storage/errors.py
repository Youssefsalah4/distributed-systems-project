"""Exceptions raised by the storage package (so callers never have to catch sqlite3 types)."""
from __future__ import annotations

from typing import Iterable


class StorageError(Exception):
    """Base class for all storage errors."""


class DatabaseError(StorageError):
    """A SQLite operation failed (open, query, corrupt data, ...)."""


class ExperimentNotFoundError(StorageError):
    def __init__(self, missing_ids: Iterable[int]) -> None:
        self.missing_ids = sorted(set(missing_ids))
        super().__init__(f"Experiment id(s) not found: {self.missing_ids}")


class ExportError(StorageError):
    """CSV/PDF export failed."""
