"""CSV export of stored experiments. Pure formatting: it receives already-loaded
``StoredExperiment`` objects and never touches the database.

Layout: one row per experiment, readable column names. Nested values (worker times,
task distribution, parameters) are written as compact JSON inside one cell, so the file
stays rectangular and a program can still parse every cell. Missing optional values are
written as empty cells.
"""
from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, List, Sequence, Tuple, Union

from storage import serialization
from storage.errors import ExportError
from storage.experiment_repository import StoredExperiment

logger = logging.getLogger(__name__)


def _json_cell(value: Any) -> str:
    return json.dumps(serialization.to_jsonable(value), separators=(",", ":"), sort_keys=False)


def _num(value: Any) -> Any:
    return "" if value is None else round(value, 6) if isinstance(value, float) else value


def _text(value: Any) -> str:
    return "" if value is None else str(value)


# (column header, function extracting the cell from a StoredExperiment)
_COLUMNS: List[Tuple[str, Callable[[StoredExperiment], Any]]] = [
    ("Experiment ID", lambda e: e.id),
    ("Created At (UTC)", lambda e: e.created_at.isoformat(timespec="seconds")),
    ("Algorithm", lambda e: e.result.config.algorithm),
    ("Execution Mode", lambda e: e.result.config.mode),
    ("Dataset Size", lambda e: e.result.config.dataset_size),
    ("Dataset Path", lambda e: _text(e.result.config.dataset_path)),
    ("Workers", lambda e: e.result.config.num_workers),
    ("Chunk Size", lambda e: e.result.config.chunk_size),
    ("Scheduling Policy", lambda e: e.result.config.scheduling_policy),
    ("Repetitions", lambda e: e.result.config.repetitions),
    ("Seed", lambda e: e.result.config.seed),
    ("Simulated Failure", lambda e: "true" if e.result.config.simulate_failure else "false"),
    ("Total Time (s)", lambda e: _num(e.result.total_time_sec)),
    ("Peak RAM (MB)", lambda e: _num(e.result.peak_ram_mb)),
    ("Communication Overhead (s)", lambda e: _num(e.result.comm_overhead_sec)),
    ("Worker Execution Times (s)", lambda e: _json_cell(e.result.worker_times)),
    ("Task Distribution", lambda e: _json_cell(e.result.task_distribution)),
    ("Parameters", lambda e: _json_cell(e.result.config.params)),
    ("Fault Events", lambda e: _json_cell(e.result.fault_events)),
]

COLUMN_NAMES: Sequence[str] = tuple(name for name, _ in _COLUMNS)


class CSVExporter:
    def export(self, experiments: Iterable[StoredExperiment], path: Union[str, Path]) -> Path:
        """Write one row per experiment (header only if the iterable is empty)."""
        target = Path(path)
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\r\n")
        writer.writerow(COLUMN_NAMES)
        count = 0
        for exp in experiments:
            writer.writerow([extract(exp) for _, extract in _COLUMNS])
            count += 1
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            # utf-8-sig: Excel opens the file with the right encoding; other tools ignore the BOM.
            with open(target, "w", encoding="utf-8-sig", newline="") as fh:
                fh.write(buffer.getvalue())
        except OSError as exc:
            raise ExportError(f"Cannot write CSV to {target}: {exc}") from exc
        logger.info("Exported %d experiment(s) to %s", count, target)
        return target

    def export_one(self, experiment: StoredExperiment, path: Union[str, Path]) -> Path:
        return self.export([experiment], path)
