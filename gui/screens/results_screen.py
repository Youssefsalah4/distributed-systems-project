"""Screen 3: Results, 4 Charts (M7), Experiment History (M5), and CSV/PDF Export."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from storage.csv_exporter import CSVExporter
from storage.experiment_repository import StoredExperiment
from storage.pdf_exporter import PDFExporter
from viz.charts import (
    plot_chunk_size_impact,
    plot_execution_times,
    plot_speedup_and_efficiency,
    plot_worker_timeline,
)
from viz.metrics import compute_speedup, summarize_results_by_group


class ResultsScreen(QWidget):
    """Screen 3: Embedded 4 Matplotlib charts, history table, and CSV/PDF export."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._experiments: List[StoredExperiment] = []
        self._selected: Optional[StoredExperiment] = None
        self._timelines: Dict[int, list] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header + Export buttons
        header_row = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Results & Performance Analytics")
        title.setObjectName("SectionTitle")
        sub = QLabel("Inspect evaluation metrics, all 4 required Matplotlib charts, and experiment history.")
        sub.setObjectName("SectionSub")
        title_box.addWidget(title)
        title_box.addWidget(sub)

        self.export_csv_btn = QPushButton("Export to CSV")
        self.export_csv_btn.setObjectName("SecondaryBtn")
        self.export_csv_btn.clicked.connect(self._export_csv)

        self.export_pdf_btn = QPushButton("Export PDF Report")
        self.export_pdf_btn.setObjectName("PrimaryBtn")
        self.export_pdf_btn.clicked.connect(self._export_pdf)

        header_row.addLayout(title_box)
        header_row.addStretch()
        header_row.addWidget(self.export_csv_btn)
        header_row.addWidget(self.export_pdf_btn)
        root.addLayout(header_row)

        # Summary Strip
        summary_card = QFrame()
        summary_card.setObjectName("Card")
        sum_lay = QHBoxLayout(summary_card)
        sum_lay.setContentsMargins(16, 10, 16, 10)
        self.summary_label = QLabel("Run an experiment or select a row from Experiment History to inspect metrics.")
        self.summary_label.setStyleSheet("font-weight: 600; color: #1e3a5f;")
        sum_lay.addWidget(self.summary_label)
        root.addWidget(summary_card)

        # Vertical Splitter: Top = 4 Chart Tabs, Bottom = History Table
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.tabs = QTabWidget()
        self._tab_holders: Dict[str, QVBoxLayout] = {}
        for key, label in [
            ("modes", "1. Execution Time (3 Modes)"),
            ("speedup", "2. Speedup && Efficiency"),
            ("chunk", "3. Chunk Size Impact"),
            ("timeline", "4. Worker Timeline (Gantt)"),
        ]:
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(8, 8, 8, 8)
            self._tab_holders[key] = lay
            self.tabs.addTab(page, label)
        splitter.addWidget(self.tabs)

        # History Table
        hist_box = QWidget()
        hist_lay = QVBoxLayout(hist_box)
        hist_lay.setContentsMargins(0, 6, 0, 0)
        hist_lbl = QLabel("Experiment History (SQLite)")
        hist_lbl.setObjectName("CardTitle")
        hist_lay.addWidget(hist_lbl)

        self.history_table = QTableWidget(0, 8)
        self.history_table.setHorizontalHeaderLabels([
            "ID", "Algorithm", "Mode", "Size", "Workers", "Chunk", "Time (s)", "Peak RAM (MB)"
        ])
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.itemSelectionChanged.connect(self._on_row_selected)
        hist_lay.addWidget(self.history_table)

        splitter.addWidget(hist_box)
        splitter.setSizes([460, 220])
        root.addWidget(splitter, stretch=1)

    def _set_canvas(self, key: str, fig) -> None:
        lay = self._tab_holders[key]
        while lay.count():
            item = lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        canvas = FigureCanvas(fig)
        lay.addWidget(canvas)

    def load_experiments(
            self,
            experiments: List[StoredExperiment],
            timelines: Optional[Dict[int, list]] = None,
    ) -> None:
        if timelines is not None:
            self._timelines = dict(timelines)
        self._experiments = list(experiments)
        self.history_table.setRowCount(len(self._experiments))
        for row, st in enumerate(self._experiments):
            r = st.result
            c = r.config
            vals = [
                str(st.id),
                c.algorithm,
                c.mode,
                f"{c.dataset_size:,}",
                str(c.num_workers),
                f"{c.chunk_size:,}",
                f"{r.total_time_sec:.4f}",
                f"{r.peak_ram_mb:.1f}",
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col in (0, 3, 4, 5, 6, 7):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.history_table.setItem(row, col, item)

        if self._experiments:
            self.history_table.selectRow(0)
            self._selected = self._experiments[0]
            self._render_charts(self._selected)
        else:
            self._selected = None
            self._render_charts(None)

    def _on_row_selected(self) -> None:
        rows = self.history_table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._experiments):
            self._selected = self._experiments[idx]
            self._render_charts(self._selected)

    def _render_charts(self, selected: Optional[StoredExperiment]) -> None:
        if selected is None and not self._experiments:
            self._set_canvas("modes", plot_execution_times({}))
            self._set_canvas("speedup", plot_speedup_and_efficiency([], {}))
            self._set_canvas("chunk", plot_chunk_size_impact([], []))
            self._set_canvas("timeline", plot_worker_timeline([]))
            return

        target = selected or self._experiments[0]
        res = target.result
        cfg = res.config

        # Summary strip
        self.summary_label.setText(
            f"Selected #{target.id}: {cfg.algorithm.upper()} ({cfg.mode})  |  "
            f"Size: {cfg.dataset_size:,}  |  Workers: {cfg.num_workers}  |  "
            f"Time: {res.total_time_sec:.4f}s  |  Peak RAM: {res.peak_ram_mb:.1f} MB  |  "
            f"Comm Overhead: {res.comm_overhead_sec:.4f}s"
        )

        # 1. Execution Time across modes for matching algorithm & size
        same_algo = [e.result for e in self._experiments if e.result.config.algorithm == cfg.algorithm]
        summaries = summarize_results_by_group(same_algo)
        same_size_summaries = [s for s in summaries if s.dataset_size == cfg.dataset_size]

        mode_times: Dict[str, float] = {}
        for s in same_size_summaries:
            mode_times[s.mode] = s.avg_time_sec
        if not mode_times:
            mode_times = {cfg.mode: res.total_time_sec}
        self._set_canvas(
            "modes",
            plot_execution_times(mode_times, title=f"{cfg.algorithm.title()} Execution Time ({cfg.dataset_size:,} records)"),
        )

        # 2. Speedup & Efficiency vs Workers (requires a Sequential baseline for the same algo & size)
        seq_times = [
            r.total_time_sec
            for r in same_algo
            if r.config.mode == "sequential" and r.config.dataset_size == cfg.dataset_size
        ]
        if not seq_times:
            self._set_canvas("speedup", plot_speedup_and_efficiency([], {}))
        else:
            t_seq = sum(seq_times) / len(seq_times)
            worker_set = sorted({s.num_workers for s in same_size_summaries if s.mode != "sequential"})
            spd_by_mode: Dict[str, List[float]] = {}
            for mode_name in ("multiprocessing", "dask"):
                pts = []
                for w in worker_set:
                    matches = [
                        s.avg_time_sec
                        for s in same_size_summaries
                        if s.mode == mode_name and s.num_workers == w
                    ]
                    if matches:
                        pts.append(round(compute_speedup(t_seq, matches[0]), 3))
                if pts:
                    spd_by_mode[mode_name] = pts
            self._set_canvas(
                "speedup",
                plot_speedup_and_efficiency(
                    worker_set[:len(next(iter(spd_by_mode.values()), []))],
                    spd_by_mode,
                ),
            )

        # 3. Chunk Size Impact
        chunk_rows = sorted(
            [s for s in same_size_summaries if s.mode == cfg.mode],
            key=lambda s: s.chunk_size,
        )
        if chunk_rows:
            self._set_canvas(
                "chunk",
                plot_chunk_size_impact(
                    [c.chunk_size for c in chunk_rows],
                    [c.avg_time_sec for c in chunk_rows],
                    comm_overhead_sec=[c.avg_comm_overhead_sec for c in chunk_rows],
                ),
            )
        else:
            self._set_canvas(
                "chunk",
                plot_chunk_size_impact([cfg.chunk_size], [res.total_time_sec], comm_overhead_sec=[res.comm_overhead_sec]),
            )

        # 4. Worker Timeline Gantt
        timeline_events = res.task_timeline or self._timelines.get(target.id, [])
        self._set_canvas(
            "timeline",
            plot_worker_timeline(
                timeline_events,
                title=f"Worker Timeline — {cfg.algorithm.title()} ({cfg.mode}, {cfg.num_workers}w)",
            ),
        )

    def _export_csv(self) -> None:
        if not self._experiments:
            QMessageBox.information(self, "Export CSV", "No experiments available to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Experiments to CSV", "experiments.csv", "CSV Files (*.csv)")
        if not path:
            return
        CSVExporter().export(self._experiments, path)
        QMessageBox.information(self, "Export CSV", f"Successfully exported {len(self._experiments)} experiment(s) to:\n{path}")

    def _export_pdf(self) -> None:
        target = self._selected or (self._experiments[0] if self._experiments else None)
        if target is None:
            QMessageBox.information(self, "Export PDF", "Please select or run an experiment first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export PDF Report", f"experiment_{target.id}_report.pdf", "PDF Files (*.pdf)")
        if not path:
            return
        with tempfile.TemporaryDirectory() as tmp:
            chart_paths = []
            for idx, key in enumerate(("modes", "speedup", "chunk", "timeline"), start=1):
                lay = self._tab_holders[key]
                if lay.count() and isinstance(lay.itemAt(0).widget(), FigureCanvas):
                    p = Path(tmp) / f"chart_{idx}.png"
                    lay.itemAt(0).widget().figure.savefig(p, dpi=200, bbox_inches="tight")
                    chart_paths.append(p)
            PDFExporter().export(target, path, chart_paths=chart_paths)
        QMessageBox.information(self, "Export PDF", f"PDF report saved to:\n{path}")