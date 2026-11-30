import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from core.schemas import ExperimentConfig, ExperimentResult
from storage import Database, DatabaseError, ExperimentNotFoundError, ExperimentRepository
from storage.demo.dummy_experiments import make_dummy_experiments, make_dummy_result


def make_repo(tmp_path=None):
    db = Database(":memory:" if tmp_path is None else tmp_path / "t.db")
    return ExperimentRepository(db)


def test_schema_is_created_with_expected_tables(tmp_path):
    db = Database(tmp_path / "nested" / "dir" / "t.db")
    with db.connection() as conn:
        tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    assert {"experiments", "worker_stats", "fault_events"} <= tables


def test_save_and_get_roundtrip_is_lossless():
    repo = make_repo()
    original = make_dummy_result("kmeans", "dask", 100_000, simulate_failure=True)
    exp_id = repo.save(original)
    loaded = repo.get(exp_id)
    assert loaded.id == exp_id
    assert loaded.result == original  # config, worker_times, distribution, output, fault events
    assert loaded.created_at.tzinfo is not None


def test_get_missing_returns_none_and_get_many_raises():
    repo = make_repo()
    a = repo.save(make_dummy_result())
    assert repo.get(999) is None
    with pytest.raises(ExperimentNotFoundError) as info:
        repo.get_many([a, 998, 999])
    assert info.value.missing_ids == [998, 999]


def test_get_many_keeps_requested_order():
    repo = make_repo()
    ids = [repo.save(make_dummy_result(seed=s)) for s in range(3)]
    assert [e.id for e in repo.get_many([ids[2], ids[0], ids[1]])] == [ids[2], ids[0], ids[1]]


def test_list_filters_and_ordering():
    repo = make_repo()
    base = datetime(2026, 1, 10, tzinfo=timezone.utc)
    for i, res in enumerate(make_dummy_experiments()):
        repo.save(res, created_at=base + timedelta(days=i))
    assert repo.count() == 18
    everything = repo.list_experiments()
    assert [e.id for e in everything] == sorted((e.id for e in everything), reverse=True)  # newest first
    assert len(repo.list_experiments(newest_first=False)) == 18
    assert len(repo.list_experiments(algorithm="kmeans")) == 6
    assert len(repo.list_experiments(algorithm="KMEANS")) == 6  # case-insensitive
    assert len(repo.list_experiments(mode="dask")) == 6
    assert len(repo.list_experiments(dataset_size=10_000)) == 9
    assert len(repo.list_experiments(min_dataset_size=50_000)) == 9
    assert len(repo.list_experiments(max_dataset_size=10_000)) == 9
    combined = repo.list_experiments(algorithm="graph", mode="multiprocessing", dataset_size=100_000)
    assert len(combined) == 1 and combined[0].result.config.algorithm == "graph"
    assert repo.list_experiments(algorithm="nope") == []


def test_date_filters_are_since_inclusive_until_exclusive():
    repo = make_repo()
    base = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    for d in range(5):
        repo.save(make_dummy_result(seed=d), created_at=base + timedelta(days=d))
    got = repo.list_experiments(since=base + timedelta(days=1), until=base + timedelta(days=4))
    assert len(got) == 3
    naive = repo.list_experiments(since=datetime(2026, 3, 5, 12, 0))  # naive is treated as UTC
    assert len(naive) == 1
    other_tz = timezone(timedelta(hours=5))
    assert len(repo.list_experiments(since=datetime(2026, 3, 1, 17, 0, tzinfo=other_tz))) == 5


def test_limit_and_offset():
    repo = make_repo()
    for s in range(6):
        repo.save(make_dummy_result(seed=s))
    assert len(repo.list_experiments(limit=2)) == 2
    page2 = repo.list_experiments(limit=2, offset=2)
    assert [e.id for e in page2] == [4, 3]
    assert len(repo.list_experiments(offset=4)) == 2
    with pytest.raises(ValueError):
        repo.list_experiments(limit=-1)


def test_sql_injection_attempt_is_harmless():
    repo = make_repo()
    repo.save(make_dummy_result())
    assert repo.list_experiments(algorithm="x'; DROP TABLE experiments; --") == []
    assert repo.count() == 1


def test_delete_cascades_to_child_rows():
    repo = make_repo()
    exp_id = repo.save(make_dummy_result("kmeans", "dask", 100_000, simulate_failure=True))
    assert repo.delete(exp_id) is True
    assert repo.delete(exp_id) is False
    with repo._db.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM worker_stats").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM fault_events").fetchone()[0] == 0


def test_nested_and_awkward_values_survive():
    np = pytest.importorskip("numpy")
    cfg = ExperimentConfig("kmeans", "sequential", 10, params={"grid": [1, 2, {"a": (3, 4)}], "name": "é ü 日本"})
    out = {"centroids": np.arange(6).reshape(3, 2), "inertia": np.float64(2.5), "n": np.int64(7),
           "bad": float("nan"), "inf": float("inf"), "huge": list(range(20_000))}
    repo = make_repo()
    loaded = repo.get(repo.save(ExperimentResult(cfg, 1.0, {}, 10.0, 0.0, {}, out))).result
    assert loaded.algorithm_output["centroids"] == [[0, 1], [2, 3], [4, 5]]
    assert loaded.algorithm_output["inertia"] == 2.5 and loaded.algorithm_output["n"] == 7
    assert loaded.algorithm_output["bad"] is None and loaded.algorithm_output["inf"] is None
    assert loaded.algorithm_output["huge"]["__truncated__"] is True
    assert loaded.algorithm_output["huge"]["original_length"] == 20_000
    assert loaded.config.params == {"grid": [1, 2, {"a": [3, 4]}], "name": "é ü 日本"}


def test_empty_collections_and_unmatched_worker_keys_roundtrip():
    cfg = ExperimentConfig("graph", "dask", 5, dataset_path=None)
    res = ExperimentResult(cfg, 2.0, {"w0": 1.0}, 50.0, 0.1, {"w1": 3}, {})
    repo = make_repo()
    loaded = repo.get(repo.save(res)).result
    assert loaded.worker_times == {"w0": 1.0} and loaded.task_distribution == {"w1": 3}
    assert loaded.fault_events == [] and loaded.algorithm_output == {} and loaded.config.dataset_path is None
    empty = ExperimentResult(cfg, 0.0, {}, 0.0, 0.0, {}, {})
    assert repo.get(repo.save(empty)).result == empty


def test_file_database_persists_between_instances(tmp_path):
    path = tmp_path / "persist.db"
    first = ExperimentRepository(Database(path))
    exp_id = first.save(make_dummy_result())
    second = ExperimentRepository(Database(path))
    assert second.get(exp_id) is not None


def test_failed_save_rolls_back_everything():
    repo = make_repo()
    res = make_dummy_result()
    res.config.dataset_size = None  # violates NOT NULL on experiments
    with pytest.raises(DatabaseError):
        repo.save(res)
    assert repo.count() == 0


def test_unopenable_path_raises_database_error(tmp_path):
    with pytest.raises(DatabaseError):
        Database(tmp_path)  # a directory is not a database file


def test_newer_schema_version_is_refused(tmp_path):
    path = tmp_path / "future.db"
    raw = sqlite3.connect(path)
    raw.execute("PRAGMA user_version = 99")
    raw.commit()
    raw.close()
    with pytest.raises(DatabaseError):
        Database(path)


def test_corrupt_json_in_a_row_is_reported():
    repo = make_repo()
    exp_id = repo.save(make_dummy_result())
    with repo._db.connection() as conn:
        conn.execute("UPDATE experiments SET params_json = '{broken' WHERE id = ?", (exp_id,))
    with pytest.raises(DatabaseError):
        repo.get(exp_id)
