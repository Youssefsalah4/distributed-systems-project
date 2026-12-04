"""Saving and loading ``ExperimentResult`` objects. The only module that knows both the
dataclasses and the table layout. All SQL values are bound parameters (``?``); the only text
interpolated into SQL is constant fragments written in this file.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from core.schemas import ExperimentConfig, ExperimentResult
from storage import serialization
from storage.database import Database
from storage.errors import DatabaseError, ExperimentNotFoundError
from core.schemas import ExperimentConfig, ExperimentResult, TaskEvent

logger = logging.getLogger(__name__)

_IN_CHUNK = 500  # stay far below SQLite's bound-variable limit


@dataclass(frozen=True)
class StoredExperiment:
    """An ``ExperimentResult`` plus the database-assigned identity. The shared contract has no
    id or timestamp, so they live here instead of in ``core/schemas.py``."""

    id: int
    created_at: datetime
    result: ExperimentResult


def _to_utc_iso(moment: datetime) -> str:
    """Fixed-width UTC ISO string, so text comparison equals chronological comparison."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)  # naive datetimes are treated as UTC
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _chunks(items: Sequence[int], size: int) -> Iterator[Sequence[int]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class ExperimentRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    # ---- write ------------------------------------------------------------
    def save(self, result: ExperimentResult, created_at: Optional[datetime] = None) -> int:
        """Store one result in a single transaction and return its new id."""
        cfg = result.config
        stamp = _to_utc_iso(created_at or datetime.now(timezone.utc))
        with self._db.connection() as conn:
            cur = conn.execute(
                """INSERT INTO experiments (
                       created_at, algorithm, mode, dataset_size, dataset_path, num_workers,
                       chunk_size, scheduling_policy, simulate_failure, repetitions, seed,
                       params_json, total_time_sec, peak_ram_mb, comm_overhead_sec,
                       algorithm_output_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    stamp, cfg.algorithm, cfg.mode, cfg.dataset_size, cfg.dataset_path,
                    cfg.num_workers, cfg.chunk_size, cfg.scheduling_policy,
                    int(cfg.simulate_failure), cfg.repetitions, cfg.seed,
                    serialization.dumps(cfg.params), result.total_time_sec, result.peak_ram_mb,
                    result.comm_overhead_sec, serialization.dumps(result.algorithm_output),
                ),
            )
            exp_id = int(cur.lastrowid)
            worker_ids = list(dict.fromkeys([*result.worker_times, *result.task_distribution]))
            conn.executemany(
                "INSERT INTO worker_stats (experiment_id, worker_id, exec_time_sec, tasks_done) "
                "VALUES (?, ?, ?, ?)",
                [
                    (exp_id, str(w), result.worker_times.get(w), result.task_distribution.get(w))
                    for w in worker_ids
                ],
            )
            conn.executemany(
                "INSERT INTO fault_events (experiment_id, seq, event) VALUES (?, ?, ?)",
                [(exp_id, i, str(e)) for i, e in enumerate(result.fault_events)],
            )
            conn.executemany(
                "INSERT INTO task_timeline (experiment_id, seq, worker_id, task_id, start_sec, end_sec, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (exp_id, i, str(ev.worker_id), str(ev.task_id), float(ev.start_sec), float(ev.end_sec),
                     str(ev.status))
                    for i, ev in enumerate(result.task_timeline)
                ],
            )
        logger.info("Saved experiment %s (%s/%s)", exp_id, cfg.algorithm, cfg.mode)
        return exp_id

    def delete(self, experiment_id: int) -> bool:
        with self._db.connection() as conn:
            cur = conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
            return cur.rowcount > 0

    # ---- read ---------------------------------------------------------------
    def get(self, experiment_id: int) -> Optional[StoredExperiment]:
        with self._db.connection() as conn:
            rows = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchall()
            found = self._hydrate(conn, rows)
        return found[0] if found else None

    def get_many(self, experiment_ids: Sequence[int]) -> List[StoredExperiment]:
        """Load experiments for comparison, in the requested order. Raises if any id is missing."""
        ids = list(experiment_ids)
        by_id: Dict[int, StoredExperiment] = {}
        with self._db.connection() as conn:
            for chunk in _chunks(ids, _IN_CHUNK):
                marks = ",".join("?" * len(chunk))  # only '?' characters are interpolated
                rows = conn.execute(f"SELECT * FROM experiments WHERE id IN ({marks})", list(chunk)).fetchall()
                by_id.update({s.id: s for s in self._hydrate(conn, rows)})
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ExperimentNotFoundError(missing)
        return [by_id[i] for i in ids]

    def list_experiments(
        self,
        *,
        algorithm: Optional[str] = None,
        mode: Optional[str] = None,
        dataset_size: Optional[int] = None,
        min_dataset_size: Optional[int] = None,
        max_dataset_size: Optional[int] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        newest_first: bool = True,
    ) -> List[StoredExperiment]:
        """All filters are optional and combine with AND. ``since`` is inclusive, ``until`` exclusive."""
        if (limit is not None and limit < 0) or offset < 0:
            raise ValueError("limit and offset must be >= 0")
        clauses: List[str] = []
        params: List[object] = []
        for column, op, value in (
            ("algorithm", "=", algorithm),
            ("mode", "=", mode),
            ("dataset_size", "=", dataset_size),
            ("dataset_size", ">=", min_dataset_size),
            ("dataset_size", "<=", max_dataset_size),
        ):
            if value is not None:
                clauses.append(f"{column} {op} ?")
                params.append(value)
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(_to_utc_iso(since))
        if until is not None:
            clauses.append("created_at < ?")
            params.append(_to_utc_iso(until))

        direction = "DESC" if newest_first else "ASC"
        sql = "SELECT * FROM experiments"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += f" ORDER BY created_at {direction}, id {direction}"
        if limit is not None or offset:
            sql += " LIMIT ? OFFSET ?"
            params += [-1 if limit is None else limit, offset]

        with self._db.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return self._hydrate(conn, rows)

    def count(self) -> int:
        with self._db.connection() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])

    # ---- row -> object --------------------------------------------------------
    def _hydrate(self, conn, rows) -> List[StoredExperiment]:
        ids = [r["id"] for r in rows]
        workers: Dict[int, List[Tuple[str, Optional[float], Optional[int]]]] = defaultdict(list)
        events: Dict[int, List[str]] = defaultdict(list)
        timelines: Dict[int, List[TaskEvent]] = defaultdict(list)
        for chunk in _chunks(ids, _IN_CHUNK):
            marks = ",".join("?" * len(chunk))
            for r in conn.execute(
                    "SELECT experiment_id, worker_id, exec_time_sec, tasks_done FROM worker_stats "
                    f"WHERE experiment_id IN ({marks}) ORDER BY rowid", list(chunk)
            ):
                workers[r["experiment_id"]].append((r["worker_id"], r["exec_time_sec"], r["tasks_done"]))
            for r in conn.execute(
                    f"SELECT experiment_id, event FROM fault_events WHERE experiment_id IN ({marks}) "
                    "ORDER BY experiment_id, seq", list(chunk)
            ):
                events[r["experiment_id"]].append(r["event"])
            for r in conn.execute(
                    "SELECT experiment_id, worker_id, task_id, start_sec, end_sec, status FROM task_timeline "
                    f"WHERE experiment_id IN ({marks}) ORDER BY experiment_id, seq", list(chunk)
            ):
                timelines[r["experiment_id"]].append(
                    TaskEvent(
                        worker_id=r["worker_id"],
                        task_id=r["task_id"],
                        start_sec=r["start_sec"],
                        end_sec=r["end_sec"],
                        status=r["status"],
                    )
                )
        return [self._build(r, workers[r["id"]], events[r["id"]], timelines[r["id"]]) for r in rows]

    @staticmethod
    def _build(
            row,
            worker_rows,
            fault_events: Iterable[str],
            task_timeline: Iterable[TaskEvent] = (),
    ) -> StoredExperiment:
        try:
            config = ExperimentConfig(
                algorithm=row["algorithm"],
                mode=row["mode"],
                dataset_size=row["dataset_size"],
                dataset_path=row["dataset_path"],
                params=serialization.loads(row["params_json"]),
                num_workers=row["num_workers"],
                chunk_size=row["chunk_size"],
                scheduling_policy=row["scheduling_policy"],
                simulate_failure=bool(row["simulate_failure"]),
                repetitions=row["repetitions"],
                seed=row["seed"],
            )
            result = ExperimentResult(
                config=config,
                total_time_sec=row["total_time_sec"],
                worker_times={w: t for w, t, _ in worker_rows if t is not None},
                peak_ram_mb=row["peak_ram_mb"],
                comm_overhead_sec=row["comm_overhead_sec"],
                task_distribution={w: n for w, _, n in worker_rows if n is not None},
                algorithm_output=serialization.loads(row["algorithm_output_json"]),
                fault_events=list(fault_events),
                task_timeline=list(task_timeline),
            )
            created = datetime.fromisoformat(row["created_at"])
        except ValueError as exc:  # bad JSON or bad timestamp in the stored row
            raise DatabaseError(f"Experiment {row['id']} has corrupt stored data: {exc}") from exc
        return StoredExperiment(id=row["id"], created_at=created, result=result)
