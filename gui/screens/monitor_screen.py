"""Screen 2: Live Monitor."""
from __future__ import annotations

from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.schemas import LiveMetrics


class MonitorScreen(QWidget):
    """Screen 2: Real-time progress, CPU/RAM telemetry, active workers, and recovery log."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _make_kpi_card(self, label_text: str, initial: str = "0") -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(4)
        lbl = QLabel(label_text)
        lbl.setObjectName("KpiLabel")
        val = QLabel(initial)
        val.setObjectName("KpiValue")
        lay.addWidget(lbl)
        lay.addWidget(val)
        return card, val

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        header_row = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Live Execution Monitor")
        title.setObjectName("SectionTitle")
        sub = QLabel("Real-time system telemetry, worker activity, and Dask fault-recovery events.")
        sub.setObjectName("SectionSub")
        title_box.addWidget(title)
        title_box.addWidget(sub)

        self.status_badge = QLabel("IDLE")
        self.status_badge.setStyleSheet(
            "background:#e2e8f0; color:#334155; font-weight:800; padding:6px 14px; border-radius:14px;"
        )
        header_row.addLayout(title_box)
        header_row.addStretch()
        header_row.addWidget(self.status_badge)
        root.addLayout(header_row)

        # Progress bar card
        prog_card = QFrame()
        prog_card.setObjectName("Card")
        prog_lay = QVBoxLayout(prog_card)
        prog_lay.setContentsMargins(16, 12, 16, 12)
        self.mode_label = QLabel("Current Mode: —")
        self.mode_label.setObjectName("CardTitle")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_lay.addWidget(self.mode_label)
        prog_lay.addWidget(self.progress_bar)
        root.addWidget(prog_card)

        # 6 KPI Cards
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(12)
        c1, self.val_workers = self._make_kpi_card("Active Workers", "0")
        c2, self.val_completed = self._make_kpi_card("Completed Tasks", "0")
        c3, self.val_failed = self._make_kpi_card("Failed Tasks", "0")
        c4, self.val_cpu = self._make_kpi_card("CPU Usage", "0.0%")
        c5, self.val_ram = self._make_kpi_card("RAM Usage", "0.0 MB")
        c6, self.val_elapsed = self._make_kpi_card("Elapsed Time", "0.00s")

        kpi_grid.addWidget(c1, 0, 0)
        kpi_grid.addWidget(c2, 0, 1)
        kpi_grid.addWidget(c3, 0, 2)
        kpi_grid.addWidget(c4, 1, 0)
        kpi_grid.addWidget(c5, 1, 1)
        kpi_grid.addWidget(c6, 1, 2)
        root.addLayout(kpi_grid)

        # Console Log
        log_header = QHBoxLayout()
        log_title = QLabel("Execution & Fault-Recovery Log")
        log_title.setObjectName("CardTitle")
        clear_btn = QPushButton("Clear Log")
        clear_btn.setObjectName("SecondaryBtn")
        clear_btn.clicked.connect(lambda: self.log_console.clear())
        log_header.addWidget(log_title)
        log_header.addStretch()
        log_header.addWidget(clear_btn)
        root.addLayout(log_header)

        self.log_console = QPlainTextEdit()
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        root.addWidget(self.log_console, stretch=1)

    def reset_for_run(self, mode_text: str) -> None:
        self.mode_label.setText(f"Current Mode: {mode_text}")
        self.progress_bar.setValue(0)
        self.val_workers.setText("0")
        self.val_completed.setText("0")
        self.val_failed.setText("0")
        self.val_cpu.setText("0.0%")
        self.val_ram.setText("0.0 MB")
        self.val_elapsed.setText("0.00s")
        self.set_status("RUNNING", "#dbeafe", "#1d4ed8")

    def set_status(self, text: str, bg: str, fg: str) -> None:
        self.status_badge.setText(text)
        self.status_badge.setStyleSheet(
            f"background:{bg}; color:{fg}; font-weight:800; padding:6px 14px; border-radius:14px;"
        )

    def update_metrics(self, m: LiveMetrics) -> None:
        self.progress_bar.setValue(int(round(m.progress_pct)))
        self.val_workers.setText(str(m.active_workers))
        self.val_completed.setText(str(m.completed_tasks))
        self.val_failed.setText(str(m.failed_tasks))
        if m.cpu_pct > 0:
            self.val_cpu.setText(f"{m.cpu_pct:.1f}%")
        if m.ram_mb > 0:
            self.val_ram.setText(f"{m.ram_mb:.1f} MB")
        self.val_elapsed.setText(f"{m.elapsed_sec:.2f}s")

    def append_log(self, line: str) -> None:
        self.log_console.appendPlainText(line)
