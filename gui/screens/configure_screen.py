"""Screen 1: Configure & Run."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.schemas import ExperimentConfig


class ConfigureScreen(QWidget):
    """Screen 1: Problem, Dataset, Execution Mode & Scheduling configuration."""

    start_requested = pyqtSignal(object)  # ExperimentConfig
    stop_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _wrap_stepper(self, spin: QAbstractSpinBox) -> QWidget:
        """Wrap a SpinBox with clean '-' and '+' buttons."""
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setAlignment(Qt.AlignmentFlag.AlignCenter)

        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        btn_minus = QPushButton("-")
        btn_minus.setObjectName("StepBtn")
        btn_minus.clicked.connect(spin.stepDown)

        btn_plus = QPushButton("+")
        btn_plus.setObjectName("StepBtn")
        btn_plus.clicked.connect(spin.stepUp)

        row.addWidget(btn_minus)
        row.addWidget(spin, stretch=1)
        row.addWidget(btn_plus)
        container._step_buttons = (btn_minus, btn_plus)
        return container

    def _set_stepper_enabled(self, container: QWidget, spin: QAbstractSpinBox, enabled: bool) -> None:
        spin.setEnabled(enabled)
        for b in getattr(container, "_step_buttons", ()):
            b.setEnabled(enabled)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        # Header
        title = QLabel("Configure & Run Experiment")
        title.setObjectName("SectionTitle")
        sub = QLabel("Select a computational workload, dataset source, parallel execution mode, and fault-tolerance options.")
        sub.setObjectName("SectionSub")
        root.addWidget(title)
        root.addWidget(sub)

        grid = QGridLayout()
        grid.setSpacing(16)

        # ---- Card 1: Workload & Parameters ----
        card_prob = QFrame()
        card_prob.setObjectName("Card")
        prob_layout = QVBoxLayout(card_prob)
        prob_layout.setContentsMargins(16, 14, 16, 14)
        prob_layout.setSpacing(10)

        lbl_prob = QLabel("1. Problem & Algorithm Parameters")
        lbl_prob.setObjectName("CardTitle")
        prob_layout.addWidget(lbl_prob)

        form_prob = QFormLayout()
        form_prob.setSpacing(10)
        self.algo_combo = QComboBox()
        self.algo_combo.addItem("K-Means Clustering (Problem 1)", "kmeans")
        self.algo_combo.addItem("Graph Processing (Problem 2)", "graph")
        self.algo_combo.currentIndexChanged.connect(self._on_algo_changed)
        form_prob.addRow("Workload:", self.algo_combo)
        prob_layout.addLayout(form_prob)

        self.param_stack = QStackedWidget()

        # K-Means params
        km_page = QWidget()
        km_form = QFormLayout(km_page)
        km_form.setContentsMargins(0, 0, 0, 0)
        km_form.setSpacing(10)
        self.k_spin = QSpinBox()
        self.k_spin.setRange(2, 50)
        self.k_spin.setValue(5)
        self.max_iter_spin = QSpinBox()
        self.max_iter_spin.setRange(10, 500)
        self.max_iter_spin.setValue(100)
        km_form.addRow("Clusters (k):", self._wrap_stepper(self.k_spin))
        km_form.addRow("Max Iterations:", self._wrap_stepper(self.max_iter_spin))
        self.param_stack.addWidget(km_page)

        # Graph params
        gr_page = QWidget()
        gr_form = QFormLayout(gr_page)
        gr_form.setContentsMargins(0, 0, 0, 0)
        gr_form.setSpacing(10)
        self.graph_algo_combo = QComboBox()
        self.graph_algo_combo.addItems(["pagerank", "bfs", "shortest_path", "degree"])
        self.density_spin = QDoubleSpinBox()
        self.density_spin.setRange(0.001, 0.5)
        self.density_spin.setSingleStep(0.005)
        self.density_spin.setDecimals(3)
        self.density_spin.setValue(0.010)
        gr_form.addRow("Graph Algorithm:", self.graph_algo_combo)
        gr_form.addRow("Edge Density:", self._wrap_stepper(self.density_spin))
        self.param_stack.addWidget(gr_page)

        prob_layout.addWidget(self.param_stack)
        prob_layout.addStretch()
        grid.addWidget(card_prob, 0, 0)

        # ---- Card 2: Dataset Source ----
        card_data = QFrame()
        card_data.setObjectName("Card")
        data_layout = QVBoxLayout(card_data)
        data_layout.setContentsMargins(16, 14, 16, 14)
        data_layout.setSpacing(10)

        lbl_data = QLabel("2. Dataset Configuration")
        lbl_data.setObjectName("CardTitle")
        data_layout.addWidget(lbl_data)

        form_data = QFormLayout()
        form_data.setSpacing(10)

        self.size_combo = QComboBox()
        self.size_combo.setEditable(True)
        for sz in ("10,000", "100,000", "500,000", "1,000,000"):
            self.size_combo.addItem(sz)
        self.size_combo.setCurrentText("100,000")
        form_data.addRow("Dataset Size:", self.size_combo)

        path_row = QHBoxLayout()
        self.csv_path_edit = QLineEdit()
        self.csv_path_edit.setPlaceholderText("Optional: Leave blank to generate synthetic data")
        self.browse_btn = QPushButton("Browse CSV...")
        self.browse_btn.setObjectName("SecondaryBtn")
        self.browse_btn.clicked.connect(self._browse_csv)
        path_row.addWidget(self.csv_path_edit)
        path_row.addWidget(self.browse_btn)
        form_data.addRow("CSV File:", path_row)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        form_data.addRow("Random Seed:", self._wrap_stepper(self.seed_spin))

        data_layout.addLayout(form_data)
        data_layout.addStretch()
        grid.addWidget(card_data, 0, 1)

        # ---- Card 3: Execution, Scheduling & Fault Tolerance ----
        card_exec = QFrame()
        card_exec.setObjectName("Card")
        exec_layout = QVBoxLayout(card_exec)
        exec_layout.setContentsMargins(16, 14, 16, 14)
        exec_layout.setSpacing(10)

        lbl_exec = QLabel("3. Execution Mode, Scheduling & Fault Tolerance")
        lbl_exec.setObjectName("CardTitle")
        exec_layout.addWidget(lbl_exec)

        exec_grid = QGridLayout()
        exec_grid.setSpacing(12)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Sequential (Baseline)", "sequential")
        self.mode_combo.addItem("Multiprocessing (Multi-Core)", "multiprocessing")
        self.mode_combo.addItem("Dask Distributed (Cluster)", "dask")
        self.mode_combo.setCurrentIndex(1)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 32)
        self.workers_spin.setValue(4)
        self.workers_stepper = self._wrap_stepper(self.workers_spin)

        self.chunk_combo = QComboBox()
        self.chunk_combo.setEditable(True)
        for ch in ("100", "1,000", "10,000", "25,000", "50,000"):
            self.chunk_combo.addItem(ch)
        self.chunk_combo.setCurrentText("10,000")

        self.sched_combo = QComboBox()
        self.sched_combo.addItem("Dynamic (Least-Loaded)", "dynamic")
        self.sched_combo.addItem("Static (Round-Robin)", "static")

        self.reps_spin = QSpinBox()
        self.reps_spin.setRange(1, 10)
        self.reps_spin.setValue(3)

        self.failure_chk = QCheckBox("Simulate Dask Worker Failure (Mid-Run Kill && Recovery)")
        self.failure_chk.setEnabled(False)

        exec_grid.addWidget(QLabel("Execution Mode:"), 0, 0)
        exec_grid.addWidget(self.mode_combo, 0, 1)
        exec_grid.addWidget(QLabel("Workers:"), 0, 2)
        exec_grid.addWidget(self.workers_stepper, 0, 3)

        exec_grid.addWidget(QLabel("Chunk Size:"), 1, 0)
        exec_grid.addWidget(self.chunk_combo, 1, 1)
        exec_grid.addWidget(QLabel("Scheduling Policy:"), 1, 2)
        exec_grid.addWidget(self.sched_combo, 1, 3)

        exec_grid.addWidget(QLabel("Repetitions (Avg):"), 2, 0)
        exec_grid.addWidget(self._wrap_stepper(self.reps_spin), 2, 1)
        exec_grid.addWidget(self.failure_chk, 2, 2, 1, 2)

        exec_layout.addLayout(exec_grid)
        grid.addWidget(card_exec, 1, 0, 1, 2)

        root.addLayout(grid)

        # ---- Action Bar ----
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.stop_btn = QPushButton("Stop Experiment")
        self.stop_btn.setObjectName("DangerBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested.emit)

        self.start_btn = QPushButton("Start Experiment")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.clicked.connect(self._emit_start)

        btn_row.addWidget(self.stop_btn)
        btn_row.addWidget(self.start_btn)
        root.addLayout(btn_row)
        root.addStretch()

    def _on_algo_changed(self, idx: int) -> None:
        self.param_stack.setCurrentIndex(idx)

    def _on_mode_changed(self) -> None:
        mode = self.mode_combo.currentData()
        self._set_stepper_enabled(self.workers_stepper, self.workers_spin, mode != "sequential")
        self.failure_chk.setEnabled(mode == "dask")
        if mode != "dask":
            self.failure_chk.setChecked(False)

    def _browse_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Dataset CSV", "", "CSV Files (*.csv);;All Files (*)")
        if path:
            self.csv_path_edit.setText(path)

    def _parse_int(self, text: str, fallback: int) -> int:
        cleaned = text.replace(",", "").strip()
        try:
            return max(1, int(cleaned))
        except ValueError:
            return fallback

    def _emit_start(self) -> None:
        algo = self.algo_combo.currentData()
        mode = self.mode_combo.currentData()
        dataset_size = self._parse_int(self.size_combo.currentText(), 100000)
        chunk_size = self._parse_int(self.chunk_combo.currentText(), 10000)
        csv_path = self.csv_path_edit.text().strip() or None

        if algo == "kmeans":
            params = {
                "n_clusters": self.k_spin.value(),
                "max_iter": self.max_iter_spin.value(),
            }
        else:
            params = {
                "graph_algorithm": self.graph_algo_combo.currentText(),
                "edge_density": round(self.density_spin.value(), 4),
            }

        cfg = ExperimentConfig(
            algorithm=algo,
            mode=mode,
            dataset_size=dataset_size,
            dataset_path=csv_path,
            params=params,
            num_workers=1 if mode == "sequential" else self.workers_spin.value(),
            chunk_size=chunk_size,
            scheduling_policy=self.sched_combo.currentData(),
            simulate_failure=self.failure_chk.isChecked(),
            repetitions=self.reps_spin.value(),
            seed=self.seed_spin.value(),
        )
        self.start_requested.emit(cfg)

    def set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)