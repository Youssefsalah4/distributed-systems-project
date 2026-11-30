[project_readme.md](https://github.com/user-attachments/files/35554122/project_readme.md)
# Distributed Systems Final Project

A Python desktop application for benchmarking, monitoring, and comparing **Sequential**, **Multi-Core (`multiprocessing`)**, and **Distributed (`dask.distributed`)** execution across large-scale computational workloads.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Dask](https://img.shields.io/badge/Dask-Distributed-orange)
![GUI](https://img.shields.io/badge/GUI-PyQt6-green)
![Team](https://img.shields.io/badge/Team-7%20Members-purple)

---

## Overview

This project evaluates parallel and distributed computing trade-offs (execution time, speedup, parallel efficiency, scalability, memory usage, and communication overhead) across three large-scale problems:

1. **Large-Scale K-Means Clustering** — Manual NumPy implementation across 10k–1M+ points with `scikit-learn` validation.
2. **Large-Scale Graph Processing** — Breadth-First Search (BFS), Shortest Path, PageRank, and Degree Centrality across varying network densities.
3. **Large-Scale Monte Carlo Simulation** — Financial portfolio risk analysis (average return, loss probability, VaR, worst-case outcomes) across 100k–10M simulations.

The system also investigates **static vs. dynamic task scheduling**, **load balancing**, **chunk-size optimization**, and **fault tolerance** (worker failure detection and task recovery), all controlled through a 6-screen desktop GUI.

---

## Quick Setup

### 1. Clone the repository
```bash
git clone https://github.com/Youssefsalah4/distributed-process.git
cd distributed-process
```

### 2. Create and activate a virtual environment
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

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Project Structure & Team Ownership

Each team member owns a dedicated folder to prevent merge conflicts and overlapping edits.

| Member | Primary Domain | Owned Folder(s) | Status |
| :--- | :--- | :--- | :--- |
| **Member 1** | Core Engine, Scheduling, Load Balancing & Fault Tolerance | `core/engine/` | In Progress |
| **Member 2** | Problem 1 (Manual K-Means) & Dataset Uploader/Generator | `problems/kmeans.py`, `data/` | Ready |
| **Member 3** | Problem 2 (Graph Processing: BFS, Shortest Path, PageRank, Degree) | `problems/graph.py` | In Progress |
| **Member 4** | Problem 3 (Monte Carlo) & Automated QA Suite | `problems/monte_carlo.py`, `tests/` | In Progress |
| **Member 5** | Live Monitor (`psutil`/Dask), History DB, CSV & PDF Exporters | `monitoring/`, `storage/` | In Progress |
| **Member 6** | Desktop GUI (All 6 Screens) | `gui/` | In Progress |
| **Member 7** | Performance Metrics, All 7 Charts & Final Report | `viz/`, `report/` | In Progress |

```text
distributed-process/
├── core/
│   ├── schemas.py          # Shared dataclasses (ExperimentConfig, LiveMetrics, ExperimentResult)
│   └── engine/             # Execution runners, scheduling, load balancing, fault tolerance
├── data/                   # Synthetic dataset generator & CSV uploader
├── problems/               # K-Means, Graph Processing, and Monte Carlo implementations
├── monitoring/             # Real-time CPU, RAM, worker, and task telemetry
├── storage/                # Experiment history database & CSV/PDF exporters
├── gui/                    # 6-screen PyQt6 desktop application
├── viz/                    # Speedup, efficiency, scalability, and utilization charts
├── report/                 # Final project report assets
├── tests/                  # Automated cross-mode correctness test suite
└── requirements.txt
```

> **Shared File Rule:** `core/schemas.py` defines the shared contracts (`ExperimentConfig`, `LiveMetrics`, `ExperimentResult`) imported across all modules. Do not modify it without notifying the team first.

---

## Running Implemented Modules

All modules can be run from the project root using Python's `-m` flag.

### Dataset Generator & CSV Uploader
```bash
python -m data.dataset_manager
```

### Manual K-Means (Sequential, Multiprocessing & Dask)
```bash
python -m problems.kmeans
```

### K-Means Validation (`scikit-learn`) & Full Benchmarks
```bash
# Quick validation against scikit-learn
python -m problems.kmeans_validation

# Full 10k / 100k / 1M scaling, varying K, workers, and chunk-size benchmarks
python -m problems.kmeans_validation --benchmark
```

---

## Git Workflow (Direct to `main`)

Because every member owns a separate folder, the team works directly on `main` using these four rules:

1. **Always pull before you start coding:**
   ```bash
   git pull
   ```
2. **Only edit files inside your owned folder(s).**
3. **Only push working code** — make sure your code imports and runs cleanly before committing.
4. **Pull right before pushing:**
   ```bash
   git pull
   git add .
   git commit -m "Clear description of what you added"
   git push
   ```

---

## Tech Stack

* **Core & Compute:** Python, `numpy`, `multiprocessing`, `dask[distributed]`
* **Validation & Testing:** `scikit-learn` (validation only), `pytest`
* **Monitoring:** `psutil`
* **GUI & Visualization:** `PyQt6`, `matplotlib`

