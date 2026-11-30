import pytest

from core.schemas import ExperimentConfig, ExperimentResult
from storage import Database, ExperimentRepository, ExportError, PDFExporter
from storage.demo.dummy_experiments import make_dummy_result, make_placeholder_chart


def stored(result):
    repo = ExperimentRepository(Database(":memory:"))
    return repo.get(repo.save(result))


def pdf_text(path):
    pypdf = pytest.importorskip("pypdf")
    return "\n".join(page.extract_text() for page in pypdf.PdfReader(str(path)).pages)


def test_report_without_charts_is_a_valid_pdf(tmp_path):
    path = PDFExporter().export(stored(make_dummy_result()), tmp_path / "r.pdf")
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF") and len(data) > 2000
    assert b"/Subtype /Image" not in data
    text = pdf_text(path)
    assert "No charts were provided" in text
    assert "Configuration" in text and "Execution Summary" in text and "Task Distribution" in text


def test_report_with_charts_embeds_images(tmp_path):
    charts = [make_placeholder_chart(tmp_path / "c1.png", "A"), make_placeholder_chart(tmp_path / "c2.png", "B")]
    path = PDFExporter().export(stored(make_dummy_result()), tmp_path / "r.pdf", chart_paths=charts)
    assert path.read_bytes().count(b"/Subtype /Image") == 2


def test_content_reflects_the_experiment(tmp_path):
    exp = stored(make_dummy_result("monte_carlo", "dask", 100_000, num_workers=3, simulate_failure=True))
    text = pdf_text(PDFExporter().export(exp, tmp_path / "r.pdf"))
    assert "Monte Carlo" in text and f"Experiment #{exp.id}" in text
    assert "dask-worker-2" in text and "Fault Events" in text and "reassigned" in text
    assert "loss_probability" in text


def test_missing_and_corrupt_charts_do_not_break_the_report(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"this is not a png")
    good = make_placeholder_chart(tmp_path / "good.png")
    path = PDFExporter().export(stored(make_dummy_result()), tmp_path / "r.pdf",
                                chart_paths=[tmp_path / "missing.png", bad, good])
    assert path.read_bytes().count(b"/Subtype /Image") == 1
    text = pdf_text(path)
    assert "Chart not available: missing.png" in text and "Chart not available: bad.png" in text


def test_resource_summary_is_shown_when_given_and_n_a_when_partial(tmp_path):
    exp = stored(make_dummy_result())
    text = pdf_text(PDFExporter().export(exp, tmp_path / "a.pdf", resource_summary={
        "avg_cpu_pct": 41.5, "peak_cpu_pct": 88.0, "avg_ram_mb": 300.0, "peak_ram_mb": 512.0,
        "monitoring_overhead_sec": 0.01, "monitoring_overhead_pct": 0.5}))
    assert "41.5 %" in text and "88.0 %" in text
    partial = pdf_text(PDFExporter().export(exp, tmp_path / "b.pdf", resource_summary={"peak_ram_mb": 100.0}))
    assert "n/a" in partial
    assert "CPU data was not provided" in pdf_text(PDFExporter().export(exp, tmp_path / "c.pdf"))


def test_awkward_text_and_empty_result_do_not_break_layout(tmp_path):
    cfg = ExperimentConfig("a<b>&c", "mode & <b>", 0, params={"x": "<script>&amp;", "long": "z" * 5000})
    result = ExperimentResult(cfg, 0.0, {}, 0.0, 0.0, {}, {"matrix": [[1.5] * 400] * 40})
    path = PDFExporter().export(stored(result), tmp_path / "w.pdf")
    assert path.read_bytes().startswith(b"%PDF")


def test_zero_total_time_and_zero_tasks_do_not_divide_by_zero(tmp_path):
    cfg = ExperimentConfig("kmeans", "sequential", 1)
    result = ExperimentResult(cfg, 0.0, {"main": 0.0}, 1.0, 0.0, {"main": 0}, {"k": 1})
    assert PDFExporter().export(stored(result), tmp_path / "z.pdf").exists()


def test_creates_parent_folders_and_failure_is_wrapped(tmp_path):
    exp = stored(make_dummy_result())
    target = tmp_path / "deep" / "dir" / "r.pdf"
    assert PDFExporter().export(exp, target) == target and target.exists()
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(ExportError):
        PDFExporter().export(exp, blocker / "sub" / "r.pdf")  # parent is a file -> cannot create
