"""PDF report for one experiment (reportlab / platypus).

Charts are NOT created here (M7 owns visualization): pass image file paths via ``chart_paths``.
The report is complete without charts. Missing or unreadable chart files are skipped with a
note in the report instead of failing the export.

``resource_summary`` is an optional plain mapping with any of the keys ``avg_cpu_pct``,
``peak_cpu_pct``, ``avg_ram_mb``, ``peak_ram_mb``, ``monitoring_overhead_sec``,
``monitoring_overhead_pct`` -- exactly what ``Monitor.resource_summary()`` returns.
"""
from __future__ import annotations

import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Union
from xml.sax.saxutils import escape

from storage import serialization
from storage.errors import ExportError
from storage.experiment_repository import StoredExperiment

logger = logging.getLogger(__name__)

_ACCENT = "#2F4B7C"
_ZEBRA = "#EEF2F8"
_MAX_VALUE_CHARS = 400


def _fmt(value: Optional[float], digits: int = 3, unit: str = "") -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}{unit}"


def _shorten(text: str, limit: int = _MAX_VALUE_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _value_text(value: Any) -> str:
    """Readable text for an arbitrary result value (numpy-safe, truncated)."""
    plain = serialization.to_jsonable(value)
    if isinstance(plain, float):
        return f"{plain:,.6g}"
    if isinstance(plain, (str, int, bool)) or plain is None:
        return str(plain)
    return _shorten(json.dumps(plain, separators=(", ", ": ")))


class PDFExporter:
    def __init__(self, author: str = "Distributed Systems Benchmark") -> None:
        self._author = author

    def export(
        self,
        experiment: StoredExperiment,
        path: Union[str, Path],
        chart_paths: Sequence[Union[str, Path]] = (),
        resource_summary: Optional[Mapping[str, Optional[float]]] = None,
    ) -> Path:
        try:
            from reportlab.lib.pagesizes import A4  # lazy: the rest of `storage` works without reportlab
            from reportlab.platypus import SimpleDocTemplate
        except ImportError as exc:
            raise ExportError("PDF export needs the 'reportlab' package: pip install reportlab") from exc

        target = Path(path)
        buffer = io.BytesIO()  # build in memory so a failure never leaves a half-written file
        try:
            doc = SimpleDocTemplate(
                buffer, pagesize=A4, leftMargin=2 * 28.35, rightMargin=2 * 28.35,
                topMargin=2 * 28.35, bottomMargin=2 * 28.35,
                title=f"Experiment {experiment.id} report", author=self._author,
            )
            story = self._build_story(experiment, chart_paths, resource_summary, doc.width)
            footer = self._footer_painter(experiment)
            doc.build(story, onFirstPage=footer, onLaterPages=footer)
        except Exception as exc:
            raise ExportError(f"PDF generation failed for experiment {experiment.id}: {exc}") from exc
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(buffer.getvalue())
        except OSError as exc:
            raise ExportError(f"Cannot write PDF to {target}: {exc}") from exc
        logger.info("PDF report for experiment %s written to %s", experiment.id, target)
        return target

    # ---- content ---------------------------------------------------------------
    def _build_story(self, exp, chart_paths, resource_summary, width) -> List[Any]:
        from reportlab.lib import colors
        from reportlab.platypus import HRFlowable, Paragraph, Spacer

        styles = self._styles()
        res, cfg = exp.result, exp.result.config
        story: List[Any] = []

        def heading(text: str) -> None:
            story.extend([Spacer(1, 10), Paragraph(escape(text), styles["h2"])])

        # 1. title + metadata
        pretty = cfg.algorithm.replace("_", " ").title()
        story.append(Paragraph(f"{escape(pretty)} - Experiment Report", styles["title"]))
        story.append(Paragraph(
            f"Experiment #{exp.id} &nbsp;|&nbsp; {escape(cfg.mode)} &nbsp;|&nbsp; "
            f"{exp.created_at.astimezone(timezone.utc):%Y-%m-%d %H:%M UTC}", styles["meta"]))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor(_ACCENT), spaceAfter=6))

        # 2. configuration
        heading("Configuration")
        rows = [
            ("Algorithm", cfg.algorithm), ("Execution mode", cfg.mode),
            ("Dataset size", f"{cfg.dataset_size:,}"), ("Dataset path", cfg.dataset_path or "n/a"),
            ("Workers", cfg.num_workers), ("Chunk size", f"{cfg.chunk_size:,}"),
            ("Scheduling policy", cfg.scheduling_policy), ("Repetitions", cfg.repetitions),
            ("Seed", cfg.seed), ("Simulated failure", "yes" if cfg.simulate_failure else "no"),
        ] + [(f"Parameter: {k}", _value_text(v)) for k, v in cfg.params.items()]
        story.append(self._table(rows, None, [0.35 * width, 0.65 * width], styles))

        # 3. execution summary
        heading("Execution Summary")
        total_tasks = sum(res.task_distribution.values())
        share = f" ({100 * res.comm_overhead_sec / res.total_time_sec:.1f}% of total)" if res.total_time_sec > 0 else ""
        story.append(self._table([
            ("Total execution time", _fmt(res.total_time_sec, 3, " s")),
            ("Communication overhead", _fmt(res.comm_overhead_sec, 3, " s") + share),
            ("Peak RAM", _fmt(res.peak_ram_mb, 1, " MB")),
            ("Tasks executed", f"{total_tasks:,}"),
            ("Fault events", len(res.fault_events)),
        ], None, [0.35 * width, 0.65 * width], styles))

        # 4. CPU / RAM
        heading("Resource Usage (CPU / RAM)")
        if resource_summary:
            story.append(self._table([
                ("Average CPU", _fmt(resource_summary.get("avg_cpu_pct"), 1, " %")),
                ("Peak CPU", _fmt(resource_summary.get("peak_cpu_pct"), 1, " %")),
                ("Average RAM", _fmt(resource_summary.get("avg_ram_mb"), 1, " MB")),
                ("Peak RAM (monitor)", _fmt(resource_summary.get("peak_ram_mb"), 1, " MB")),
                ("Monitoring overhead", _fmt(resource_summary.get("monitoring_overhead_sec"), 4, " s")
                 + (f" ({resource_summary['monitoring_overhead_pct']:.2f}% of elapsed)"
                    if resource_summary.get("monitoring_overhead_pct") is not None else "")),
            ], None, [0.35 * width, 0.65 * width], styles))
        else:
            story.append(Paragraph(
                f"CPU data was not provided for this experiment. Peak RAM recorded in the result: "
                f"{_fmt(res.peak_ram_mb, 1, ' MB')}.", styles["body"]))

        # 5. worker information
        heading("Worker Information")
        if res.worker_times:
            worker_total = sum(res.worker_times.values())
            times = list(res.worker_times.values())
            rows = [(w, _fmt(t, 3), _fmt(100 * t / worker_total, 1) if worker_total > 0 else "n/a")
                    for w, t in res.worker_times.items()]
            story.append(self._table(rows, ["Worker", "Execution time (s)", "Share of worker time (%)"],
                                     [0.4 * width, 0.3 * width, 0.3 * width], styles))
            mean = worker_total / len(times)
            if len(times) > 1 and mean > 0:
                story.append(Paragraph(f"Load imbalance (slowest / mean worker time): {max(times) / mean:.2f}",
                                       styles["note"]))
        else:
            story.append(Paragraph("No per-worker execution times were recorded.", styles["body"]))

        # 6. task distribution
        heading("Task Distribution")
        if res.task_distribution:
            total = sum(res.task_distribution.values())
            rows = [(w, f"{n:,}", _fmt(100 * n / total, 1) if total > 0 else "n/a")
                    for w, n in res.task_distribution.items()]
            story.append(self._table(rows, ["Worker", "Tasks", "Share of tasks (%)"],
                                     [0.4 * width, 0.3 * width, 0.3 * width], styles))
        else:
            story.append(Paragraph("No task distribution was recorded.", styles["body"]))

        # 7. faults
        if res.fault_events:
            heading("Fault Events")
            for event in res.fault_events:
                story.append(Paragraph(f"&bull; {escape(_shorten(str(event)))}", styles["body"]))

        # 8. results
        heading("Experiment Results")
        if res.algorithm_output:
            rows = [(k, _value_text(v)) for k, v in res.algorithm_output.items()]
            story.append(self._table(rows, ["Output", "Value"], [0.3 * width, 0.7 * width], styles))
        else:
            story.append(Paragraph("The algorithm returned no output.", styles["body"]))

        # 9. charts
        heading("Performance Charts")
        story.extend(self._chart_flowables(chart_paths, width, styles))
        return story

    def _chart_flowables(self, chart_paths, width, styles) -> List[Any]:
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import Image, KeepTogether, Paragraph, Spacer

        if not chart_paths:
            return [Paragraph("No charts were provided for this report.", styles["body"])]
        flowables: List[Any] = []
        for chart in chart_paths:
            chart_path = Path(chart)
            try:
                img_w, img_h = ImageReader(str(chart_path)).getSize()
                scale = min(width / img_w, 9 * 28.35 / img_h)
                flowables.append(KeepTogether([
                    Image(str(chart_path), width=img_w * scale, height=img_h * scale),
                    Paragraph(escape(chart_path.stem.replace("_", " ")), styles["note"]),
                    Spacer(1, 8),
                ]))
            except Exception as exc:  # missing file, corrupt image, unsupported format
                logger.warning("Skipping chart %s: %s", chart_path, exc)
                flowables.append(Paragraph(
                    f"Chart not available: {escape(chart_path.name)}", styles["note"]))
        return flowables

    # ---- layout helpers ------------------------------------------------------------
    @staticmethod
    def _styles() -> Mapping[str, Any]:
        from reportlab.lib import colors
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

        base = getSampleStyleSheet()["Normal"]
        accent = colors.HexColor(_ACCENT)
        return {
            "title": ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=20, leading=24,
                                    textColor=accent, spaceAfter=2),
            "meta": ParagraphStyle("m", parent=base, fontSize=10, textColor=colors.grey, spaceAfter=4),
            "h2": ParagraphStyle("h", parent=base, fontName="Helvetica-Bold", fontSize=13, leading=16,
                                 textColor=accent, spaceAfter=4, keepWithNext=1),
            "body": ParagraphStyle("b", parent=base, fontSize=9.5, leading=12.5),
            "cell": ParagraphStyle("c", parent=base, fontSize=9, leading=11),
            "cellb": ParagraphStyle("cb", parent=base, fontName="Helvetica-Bold", fontSize=9, leading=11),
            "head": ParagraphStyle("hd", parent=base, fontName="Helvetica-Bold", fontSize=9, leading=11,
                                   textColor=colors.white),
            "note": ParagraphStyle("n", parent=base, fontSize=8.5, leading=11, textColor=colors.grey),
        }

    @staticmethod
    def _table(rows, header, col_widths, styles):
        """Table with wrapped cells. With ``header`` it is a data table; without, a key/value table."""
        from reportlab.lib import colors
        from reportlab.platypus import Paragraph, Table, TableStyle

        def cell(value: Any, style: str) -> Paragraph:
            return Paragraph(escape(_shorten(str(value))), styles[style])

        data: List[List[Any]] = []
        if header:
            data.append([cell(h, "head") for h in header])
        for row in rows:
            if header:
                data.append([cell(v, "cell") for v in row])
            else:
                data.append([cell(row[0], "cellb"), cell(row[1], "cell")])
        style = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C5CCD8")),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor(_ZEBRA)]),
        ]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_ACCENT)))
        return Table(data, colWidths=col_widths, style=TableStyle(style), repeatRows=1 if header else 0)

    @staticmethod
    def _footer_painter(exp: StoredExperiment):
        generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        def paint(canvas, doc) -> None:
            canvas.saveState()
            canvas.setFont("Helvetica", 8)
            canvas.setFillGray(0.45)
            canvas.drawString(doc.leftMargin, 28, f"Experiment #{exp.id} - generated {generated}")
            canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 28, f"Page {doc.page}")
            canvas.restoreState()

        return paint
