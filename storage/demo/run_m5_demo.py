"""End-to-end M5 demo using only M5 code and dummy data.

Run from the project root:   python -m storage.demo.run_m5_demo [--out-dir m5_demo_output]
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence

from monitoring import DummyMetricsProvider, Monitor, PsutilMetricsProvider
from storage import CSVExporter, Database, ExperimentRepository, PDFExporter
from storage.demo.dummy_experiments import make_dummy_experiments, make_placeholder_chart

log = logging.getLogger("m5.demo")


def demo_monitoring() -> dict:
    """Simulate an engine reporting tasks while the Monitor samples (dummy, then real psutil)."""
    log.info("== Monitoring with DUMMY metrics ==")
    monitor = Monitor(DummyMetricsProvider(seed=1), interval_sec=0.05,
                      on_update=lambda m: log.debug("live: %s", m))
    monitor.set_total_tasks(40)
    monitor.set_active_workers(4)
    with monitor:
        for i in range(40):
            time.sleep(0.01)
            if i == 17:
                monitor.task_failed(f"task-{i}", "simulated worker crash")
            monitor.task_completed(f"task-{i}", duration_sec=0.01)
    log.info("final snapshot: %s", monitor.snapshot())

    log.info("== Monitoring with REAL psutil metrics ==")
    real = Monitor(PsutilMetricsProvider(), interval_sec=0.1)
    real.set_total_tasks(1)
    with real:
        time.sleep(0.4)
        real.task_completed("only-task", 0.4)
    log.info("real snapshot: %s", real.snapshot())
    summary = real.resource_summary()
    log.info("resource summary: %s", summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="m5_demo_output", help="where the db, CSV and PDF files go")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary = demo_monitoring()

    log.info("== Database ==")
    db_path = out / "experiments.db"
    db_path.unlink(missing_ok=True)  # demo-owned file: always start fresh
    repo = ExperimentRepository(Database(db_path))
    now = datetime.now(timezone.utc)
    for i, result in enumerate(make_dummy_experiments()):
        repo.save(result, created_at=now - timedelta(days=i))
    log.info("saved %d experiments", repo.count())
    log.info("kmeans/dask experiments: %s",
             [e.id for e in repo.list_experiments(algorithm="kmeans", mode="dask")])
    log.info("dataset_size=100000 count: %d", len(repo.list_experiments(dataset_size=100_000)))
    log.info("last 3 days: %d", len(repo.list_experiments(since=now - timedelta(days=3))))
    first, second = repo.get_many([1, 3])
    log.info("compare #%d vs #%d: %.3fs vs %.3fs (%s vs %s)", first.id, second.id,
             first.result.total_time_sec, second.result.total_time_sec,
             first.result.config.mode, second.result.config.mode)

    log.info("== CSV ==")
    exporter = CSVExporter()
    exporter.export_one(first, out / "experiment_1.csv")
    exporter.export(repo.list_experiments(newest_first=False), out / "all_experiments.csv")
    exporter.export(repo.list_experiments(algorithm="graph"), out / "graph_experiments.csv")

    log.info("== PDF ==")
    pdf = PDFExporter()
    target = repo.list_experiments(algorithm="kmeans", mode="dask", dataset_size=100_000)[0]
    charts = [
        make_placeholder_chart(out / "charts" / "execution_time.png", "Execution time",
                               list(target.result.worker_times.values())),
        make_placeholder_chart(out / "charts" / "tasks_per_worker.png", "Tasks per worker",
                               list(target.result.task_distribution.values())),
    ]
    pdf.export(target, out / "report_with_charts.pdf", chart_paths=charts, resource_summary=summary)
    pdf.export(first, out / "report_without_charts.pdf")
    log.info("Done. Files in %s: %s", out.resolve(), sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
