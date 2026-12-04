"""Main application window with 3-screen navigation and SQLite persistence."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.schemas import ExperimentConfig, ExperimentResult, LiveMetrics
from gui.screens.configure_screen import ConfigureScreen
from gui.screens.monitor_screen import MonitorScreen
from gui.screens.results_screen import ResultsScreen
from gui.styles import APP_STYLESHEET
from gui.workers import ExperimentWorker
from storage.database import Database
from storage.experiment_repository import ExperimentRepository


class MainWindow(QMainWindow):
    def __init__(self, db_path: str | Path = "storage/experiments.db") -> None:
        super().__init__()
        self._timelines: Dict[int, list] = {}
        self.setWindowTitle("Distributed Processing Benchmark Platform")
        self.resize(1220, 780)
        self.setStyleSheet(APP_STYLESHEET)

        self._db = Database(db_path)
        self._repo = ExperimentRepository(self._db)
        self._worker: Optional[ExperimentWorker] = None

        self._build_ui()
        self.results_screen.load_experiments(
            self._repo.list_experiments(), timelines=self._timelines
        )

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(230)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(16, 20, 16, 20)
        sb_lay.setSpacing(6)

        lbl_title = QLabel("Distributed Bench")
        lbl_title.setObjectName("SidebarTitle")
        lbl_sub = QLabel("Seq • Multiprocessing • Dask")
        lbl_sub.setObjectName("SidebarSubtitle")
        sb_lay.addWidget(lbl_title)
        sb_lay.addWidget(lbl_sub)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons = []

        for idx, text in enumerate([
            "1. Configure && Run",
            "2. Live Monitor",
            "3. Results && Charts",
        ]):
            btn = QPushButton(text)
            btn.setObjectName("NavBtn")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _chk, i=idx: self.stack.setCurrentIndex(i))
            self.nav_group.addButton(btn, idx)
            sb_lay.addWidget(btn)
            self.nav_buttons.append(btn)

        self.nav_buttons[0].setChecked(True)
        sb_lay.addStretch()

        footer_lbl = QLabel("Python • PyQt6 • Dask\n7-Member Team Platform")
        footer_lbl.setStyleSheet("color: #64748b; font-size: 8.5pt;")
        footer_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft)
        sb_lay.addWidget(footer_lbl)

        outer.addWidget(sidebar)

        # Main Content Stack
        self.stack = QStackedWidget()
        self.configure_screen = ConfigureScreen()
        self.monitor_screen = MonitorScreen()
        self.results_screen = ResultsScreen()

        self.stack.addWidget(self.configure_screen)
        self.stack.addWidget(self.monitor_screen)
        self.stack.addWidget(self.results_screen)
        outer.addWidget(self.stack, stretch=1)

        # Wire signals
        self.configure_screen.start_requested.connect(self._start_experiment)
        self.configure_screen.stop_requested.connect(self._stop_experiment)

    def _switch_tab(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.nav_buttons[index].setChecked(True)

    def _start_experiment(self, config: ExperimentConfig) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        self.configure_screen.set_running(True)
        self.monitor_screen.reset_for_run(f"{config.algorithm.upper()} — {config.mode}")
        self._switch_tab(1)

        self._worker = ExperimentWorker(config, parent=self)
        self._worker.metrics_updated.connect(self._on_metrics)
        self._worker.log_message.connect(self.monitor_screen.append_log)
        self._worker.finished_result.connect(self._on_finished)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.start()

    def _stop_experiment(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()

    def _on_metrics(self, m: LiveMetrics) -> None:
        self.monitor_screen.update_metrics(m)

    def _on_finished(self, result: ExperimentResult) -> None:
        self.configure_screen.set_running(False)
        self.monitor_screen.progress_bar.setValue(100)
        self.monitor_screen.set_status("COMPLETED", "#dcfce7", "#166534")
        exp_id = self._repo.save(result)
        self._timelines[exp_id] = list(result.task_timeline or [])
        self.results_screen.load_experiments(
            self._repo.list_experiments(), timelines=self._timelines
        )
        self._switch_tab(2)

    def _on_cancelled(self) -> None:
        self.configure_screen.set_running(False)
        self.monitor_screen.set_status("STOPPED", "#fef3c7", "#92400e")

    def _on_error(self, message: str) -> None:
        self.configure_screen.set_running(False)
        self.monitor_screen.set_status("ERROR", "#fee2e2", "#991b1b")
        QMessageBox.critical(self, "Experiment Error", message)