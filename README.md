# Distributed Processing Benchmark & Monitoring Suite

A Python desktop application for executing, benchmarking, monitoring, and analyzing large-scale computational workloads across **Sequential**, **Multi-Core (`multiprocessing`)**, and **Distributed (`dask.distributed`)** execution modes.

---

## Key Features

* **Two Large-Scale Parallel Algorithms (Implemented from Scratch):**
  * **Large-Scale K-Means Clustering (`problems/kmeans.py`):** Pure NumPy vectorized Lloyd's algorithm supporting synthetic Gaussian blob generation (up to 1,000,000+ points) and custom CSV uploads, validated against `scikit-learn`.
  * **Large-Scale Graph Processing (`problems/graph.py`):** Manual implementations of **BFS & Shortest Paths**, **PageRank**, and **Degree Centrality** on configurable synthetic networks, validated against `NetworkX`.
* **Three Execution Modes:**
  * **Sequential:** Single-process reference baseline.
  * **Multi-Core:** Chunked parallel execution via Python `multiprocessing`.
  * **Distributed:** Task-based distributed execution via `dask.distributed` (`LocalCluster`).
* **Advanced Distributed Systems Capabilities:**
  * **Task Scheduling:** Configurable **Static** vs. **Dynamic** scheduling policies.
  * **Load Balancing:** Per-worker execution time tracking, imbalance detection, and load-balancing analysis.
  * **Chunk-Size Tuning:** User-configurable chunk sizes (`100`, `1,000`, `10,000`, `50,000`, etc.) to study overhead vs. utilization trade-offs.
  * **Dask Fault Tolerance:** Live mid-run worker termination, failure detection, automatic task rescheduling on surviving workers, and post-recovery correctness verification.
* **3-Screen Responsive PyQt6 Desktop GUI (`gui/`):**
  1. **Configure & Run:** Select algorithm, dataset (generate or upload CSV), execution mode, workers, chunk size, scheduling policy, repetitions, random seed, and Dask worker-failure simulation with non-blocking Start/Stop controls.
  2. **Live Monitor:** Real-time progress bar, active workers, completed/failed tasks, CPU & RAM usage (`psutil`), elapsed time, and live fault-recovery event logs.
  3. **Results & Export:** Interactive display of all 4 performance charts, SQLite-backed experiment history table, **CSV export**, and **PDF performance report export**.
* **Results Engine & Visualization (`viz/`):**
  * Computes multi-repetition averages for Execution Time, Speedup $S(n) = T(1)/T(n)$, Parallel Efficiency $E(n) = S(n)/n$, Scalability, Communication Overhead, and Peak RAM.
  * Generates all 4 required charts:
    1. Execution Time across the 3 Modes
    2. Speedup & Parallel Efficiency vs. Number of Workers
    3. Effect of Chunk Size on Execution Time
    4. Worker Timeline (Gantt chart of task execution & load balance)

---

## Installation & Setup

### Prerequisites
* Python 3.10+ recommended

### 1. Clone the Repository
```bash
git clone https://github.com/Youssefsalah4/distributed-process.git
cd distributed-process
```

### 2. Create and Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## How to Run

### Launch the Desktop Application
```bash
python -m gui
```

### Run the Automated Test Suite
Verifies cross-mode parity (`Sequential == Multiprocessing == Dask`), `scikit-learn` & `NetworkX` reference checks, uneven chunking, edge cases (`1` worker, `workers > chunks`), Dask fault-tolerance recovery, and storage/monitoring modules:
```bash
pytest -v
```

### Standalone CLI Benchmarks & Validation
```bash
# Dataset generator & CSV round-trip sanity check
python -m data.dataset_manager

# Manual K-Means across all 3 modes
python -m problems.kmeans

# K-Means scikit-learn validation & full 10k / 100k / 1M benchmark suite
python -m problems.kmeans_validation --benchmark
```

---

## Project Architecture

```text
distributed-process/
├── core/
│   ├── schemas.py                # Shared dataclasses (ExperimentConfig, ExperimentResult, TaskEvent, LiveMetrics)
│   ├── fault_tolerance.py        # Dask worker-kill simulation, failure detection & task recovery
│   └── engine/
│       ├── runner.py             # Unified 3-mode runner with cancellation & multi-repetition averaging
│       ├── scheduler.py          # Static vs. dynamic task scheduling
│       └── load_balancer.py      # Worker imbalance detection & load-balancing analysis
├── data/
│   └── dataset_manager.py        # Synthetic Gaussian dataset generator & auto-header CSV uploader
├── problems/
│   ├── kmeans.py                 # Manual K-Means (Sequential, Multiprocessing, Dask)
│   ├── kmeans_validation.py      # scikit-learn validation & scaling/chunk-size benchmark runner
│   └── graph.py                  # Manual Graph Processing (BFS, Shortest Path, PageRank, Degree Centrality)
├── monitoring/
│   ├── monitor.py                # Real-time CPU, RAM, worker & task telemetry loop
│   ├── metrics_collector.py      # Live system & worker metrics aggregation
│   └── metrics_provider.py       # Telemetry interface for GUI & Engine
├── storage/
│   ├── database.py               # SQLite schema & connection management
│   ├── experiment_repository.py  # Persistent experiment history & task_timeline storage
│   ├── serialization.py          # JSON/dataclass serialization helpers
│   ├── csv_exporter.py           # Experiment results CSV exporter
│   └── pdf_exporter.py           # Automated PDF performance report generator
├── gui/
│   ├── __main__.py               # Application entry point (`python -m gui`)
│   ├── main_window.py            # Main PyQt6 window & screen navigation
│   ├── workers.py                # Background QThread workers keeping the UI responsive
│   ├── styles.py                 # Application styling
│   └── screens/
│       ├── configure_screen.py   # Screen 1: Configure & Run
│       ├── monitor_screen.py     # Screen 2: Live Monitor
│       └── results_screen.py     # Screen 3: Results, 4 Charts, History & Export
├── viz/
│   ├── metrics.py                # Speedup, efficiency, scalability & summary statistics
│   └── charts.py                 # Matplotlib generators for all 4 required charts
├── tests/
│   ├── test_mode_parity.py       # Cross-mode & sklearn/NetworkX correctness tests
│   ├── test_edge_cases.py        # Uneven chunks, 1 worker, workers > chunks, size bounds
│   ├── test_fault_tolerance.py   # Dask mid-run worker failure & recovery tests
│   └── m5/                       # Unit tests for monitoring, SQLite DB, CSV & PDF exporters
├── report/
│   └── charts/                   # Exported high-resolution charts for the final report
└── requirements.txt
```

---

## Team Contributions

| Member | Primary Domain | Owned Modules |
| :--- | :--- | :--- |
| **Member 1** | Core Engine, Task Scheduling & Load Balancing | `core/engine/` |
| **Member 2** | Problem 1 (Manual K-Means), Dataset Pipeline & Benchmarks | `problems/kmeans.py`, `data/` |
| **Member 3** | Problem 2 (Manual Graph Processing: BFS, PageRank, Degree) | `problems/graph.py` |
| **Member 4** | Dask Fault Tolerance & Automated Correctness QA Suite | `core/fault_tolerance.py`, `tests/` |
| **Member 5** | Live Monitoring Engine, SQLite History DB, CSV & PDF Exporters | `monitoring/`, `storage/` |
| **Member 6** | 3-Screen Responsive PyQt6 Desktop GUI | `gui/` |
| **Member 7** | Results Engine (4 Charts), Performance Metrics & Final Report | `viz/`, `report/` |

---

## Tech Stack

* **Compute & Parallelism:** Python, `numpy`, `multiprocessing`, `dask[distributed]`
* **Validation & Testing:** `scikit-learn` (validation only), `networkx` (validation only), `pytest`
* **Monitoring & Storage:** `psutil`, `sqlite3`, `reportlab`
* **GUI & Visualization:** `PyQt6`, `matplotlib`