"""Shared pytest setup + automatic Testing Table (report Section 9.7)."""
import csv
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")

_rows = []


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call" or (rep.when == "setup" and rep.skipped):
        doc = (item.function.__doc__ or "").strip().splitlines()
        text = " ".join(l.strip() for l in doc)
        desc, _, expected = text.partition("Expected:")
        _rows.append({
            "Test": item.name,
            "What is tested": desc.strip(),
            "Expected": expected.strip(),
            "Result": {"passed": "PASS", "failed": "FAIL", "skipped": "SKIPPED"}[rep.outcome],
        })


def pytest_sessionfinish(session, exitstatus):
    if not _rows:
        return
    out = Path(__file__).parent
    with open(out / "testing_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(_rows[0].keys()))
        w.writeheader()
        w.writerows(_rows)
    with open(out / "testing_table.md", "w", encoding="utf-8") as f:
        f.write("| Test | What is tested | Expected | Result |\n|---|---|---|---|\n")
        for r in _rows:
            f.write(f"| `{r['Test']}` | {r['What is tested']} | {r['Expected']} | {r['Result']} |\n")


@pytest.fixture
def thread_cluster():
    """Factory: thread-based Dask cluster with N workers (fast; for non-kill tests)."""
    from distributed import Client, LocalCluster
    made = []

    def make(n_workers):
        cl = LocalCluster(n_workers=n_workers, threads_per_worker=1, processes=False,
                          dashboard_address=None)
        c = Client(cl)
        made.append((c, cl))
        return c
    yield make
    for c, cl in made:
        c.close()
        cl.close()
