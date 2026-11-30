import csv

from core.schemas import ExperimentConfig, ExperimentResult
from storage import CSVExporter, Database, ExperimentRepository
from storage.csv_exporter import COLUMN_NAMES
from storage.demo.dummy_experiments import make_dummy_experiments, make_dummy_result

import json


def stored(*results):
    repo = ExperimentRepository(Database(":memory:"))
    return [repo.get(repo.save(r)) for r in results]


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_single_export_has_readable_columns_and_correct_values(tmp_path):
    (exp,) = stored(make_dummy_result("kmeans", "dask", 100_000, num_workers=4))
    path = CSVExporter().export_one(exp, tmp_path / "one.csv")
    (row,) = read_rows(path)
    assert list(row.keys()) == list(COLUMN_NAMES)
    cfg, res = exp.result.config, exp.result
    assert row["Experiment ID"] == str(exp.id)
    assert (row["Algorithm"], row["Execution Mode"], row["Dataset Size"]) == ("kmeans", "dask", "100000")
    assert (row["Workers"], row["Chunk Size"], row["Scheduling Policy"]) == ("4", "1000", "dynamic")
    assert float(row["Total Time (s)"]) == res.total_time_sec
    assert float(row["Peak RAM (MB)"]) == res.peak_ram_mb
    assert float(row["Communication Overhead (s)"]) == res.comm_overhead_sec
    assert json.loads(row["Worker Execution Times (s)"]) == res.worker_times
    assert json.loads(row["Task Distribution"]) == res.task_distribution
    assert json.loads(row["Parameters"]) == cfg.params


def test_multiple_export_one_row_each(tmp_path):
    exps = stored(*make_dummy_experiments())
    path = CSVExporter().export(exps, tmp_path / "all.csv")
    rows = read_rows(path)
    assert len(rows) == 18
    assert [r["Experiment ID"] for r in rows] == [str(e.id) for e in exps]


def test_missing_optional_values_become_empty_cells(tmp_path):
    cfg = ExperimentConfig("graph", "sequential", 10)  # no dataset_path, no params
    (exp,) = stored(ExperimentResult(cfg, 1.0, {}, 5.0, 0.0, {}, {}))
    (row,) = read_rows(CSVExporter().export_one(exp, tmp_path / "m.csv"))
    assert row["Dataset Path"] == ""
    assert json.loads(row["Worker Execution Times (s)"]) == {}
    assert json.loads(row["Fault Events"]) == []


def test_special_characters_stay_valid_csv(tmp_path):
    cfg = ExperimentConfig("kmeans", "dask", 1, params={"note": 'has, comma "quote"\nnewline', "u": "日本"},
                           dataset_path="C:\\data\\a,b.csv")
    (exp,) = stored(ExperimentResult(cfg, 1.0, {"w,1": 1.0}, 1.0, 0.0, {"w,1": 1}, {}))
    (row,) = read_rows(CSVExporter().export_one(exp, tmp_path / "s.csv"))
    assert json.loads(row["Parameters"])["note"] == 'has, comma "quote"\nnewline'
    assert row["Dataset Path"] == "C:\\data\\a,b.csv"
    assert json.loads(row["Task Distribution"]) == {"w,1": 1}


def test_creates_parent_folders_and_returns_path(tmp_path):
    (exp,) = stored(make_dummy_result())
    target = tmp_path / "a" / "b" / "out.csv"
    assert CSVExporter().export_one(exp, target) == target and target.exists()


def test_empty_input_writes_header_only(tmp_path):
    path = CSVExporter().export([], tmp_path / "empty.csv")
    assert read_rows(path) == []
    assert path.read_text(encoding="utf-8-sig").startswith("Experiment ID,")
