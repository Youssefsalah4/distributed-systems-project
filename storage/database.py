"""SQLite connection handling and schema. Knows SQL, knows nothing about ExperimentResult.

Schema (see ``experiment_repository`` for how rows map to ``ExperimentResult``):

experiments   one row per run. Config scalars and headline results are real columns so they can be
              filtered/sorted in SQL. ``params_json`` and ``algorithm_output_json`` hold free-form
              nested data as JSON text.
worker_stats  one row per (experiment, worker): execution time AND task count together. Replaces the
              two dicts ``worker_times`` / ``task_distribution`` that share the same keys, so worker ids
              are stored once. Either value may be NULL (a worker may appear in only one dict).
fault_events  ordered list of strings, one row per event (``seq`` keeps the order).

Child tables use ON DELETE CASCADE, so deleting an experiment removes its rows.
Algorithm/mode columns are COLLATE NOCASE so "KMeans" and "kmeans" match in filters.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union

from storage.errors import DatabaseError

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_DB_PATH = "experiments.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at            TEXT    NOT NULL,
    algorithm             TEXT    NOT NULL COLLATE NOCASE,
    mode                  TEXT    NOT NULL COLLATE NOCASE,
    dataset_size          INTEGER NOT NULL,
    dataset_path          TEXT,
    num_workers           INTEGER NOT NULL,
    chunk_size            INTEGER NOT NULL,
    scheduling_policy     TEXT    NOT NULL,
    simulate_failure      INTEGER NOT NULL,
    repetitions           INTEGER NOT NULL,
    seed                  INTEGER NOT NULL,
    params_json           TEXT    NOT NULL,
    total_time_sec        REAL    NOT NULL,
    peak_ram_mb           REAL    NOT NULL,
    comm_overhead_sec     REAL    NOT NULL,
    algorithm_output_json TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS worker_stats (
    experiment_id  INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    worker_id      TEXT    NOT NULL,
    exec_time_sec  REAL,
    tasks_done     INTEGER,
    PRIMARY KEY (experiment_id, worker_id)
);
CREATE TABLE IF NOT EXISTS fault_events (
    experiment_id  INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    seq            INTEGER NOT NULL,
    event          TEXT    NOT NULL,
    PRIMARY KEY (experiment_id, seq)
);
CREATE TABLE IF NOT EXISTS task_timeline (
    experiment_id  INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    seq            INTEGER NOT NULL,
    worker_id      TEXT    NOT NULL,
    task_id        TEXT    NOT NULL,
    start_sec      REAL    NOT NULL,
    end_sec        REAL    NOT NULL,
    status         TEXT    NOT NULL,
    PRIMARY KEY (experiment_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_experiments_algorithm ON experiments(algorithm);
CREATE INDEX IF NOT EXISTS idx_experiments_mode      ON experiments(mode);
CREATE INDEX IF NOT EXISTS idx_experiments_size      ON experiments(dataset_size);
CREATE INDEX IF NOT EXISTS idx_experiments_created   ON experiments(created_at);
"""


class Database:
    """Opens connections, creates the schema, wraps every operation in a transaction.

    File databases open a short-lived connection per ``connection()`` call, so the GUI thread and
    the engine thread never share a connection. ``":memory:"`` databases vanish when their
    connection closes, so they use one shared connection guarded by a lock (handy for tests).
    """

    def __init__(self, path: Union[str, Path] = DEFAULT_DB_PATH) -> None:
        self._path = str(path)
        self._in_memory = self._path == ":memory:"
        self._shared: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()
        if not self._in_memory:
            try:
                Path(self._path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise DatabaseError(f"Cannot create folder for database {self._path!r}: {exc}") from exc
        self._initialize()

    @property
    def path(self) -> str:
        return self._path

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection; commit on success, roll back and wrap sqlite errors on failure."""
        conn = self._acquire()
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(f"SQLite operation failed: {exc}") from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            self._release(conn)

    def close(self) -> None:
        with self._lock:
            if self._shared is not None:
                self._shared.close()
                self._shared = None

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ---- internals ----------------------------------------------------------
    def _initialize(self) -> None:
        with self.connection() as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise DatabaseError(
                    f"Database schema version {version} is newer than supported ({SCHEMA_VERSION})"
                )
            conn.executescript(_SCHEMA)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")  # constant int, not user input

    def _acquire(self) -> sqlite3.Connection:
        if self._in_memory:
            self._lock.acquire()
            try:
                if self._shared is None:
                    self._shared = self._open(check_same_thread=False)
                return self._shared
            except BaseException:
                self._lock.release()
                raise
        return self._open(check_same_thread=True)

    def _release(self, conn: sqlite3.Connection) -> None:
        if self._in_memory:
            self._lock.release()
        else:
            conn.close()

    def _open(self, check_same_thread: bool) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(self._path, timeout=5.0, check_same_thread=check_same_thread)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            return conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"Cannot open database {self._path!r}: {exc}") from exc
