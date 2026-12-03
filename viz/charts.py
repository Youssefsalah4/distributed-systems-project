"""Results visualization engine for Member 7 (Spec Section 2C).

Produces the 4 required Matplotlib charts:
1. Execution Time Comparison across the 3 modes (Sequential, Multiprocessing, Dask)
2. Speedup S(n) & Parallel Efficiency E(n) vs. Number of Workers
3. Chunk Size vs. Execution Time (with communication overhead)
4. Worker Timeline Gantt Chart (per-task start/end + fault-recovery status)

Every plotting function returns a ``matplotlib.figure.Figure`` (for embedding in
Member 6's PyQt6 GUI) and optionally saves a 220-DPI PNG when ``save_path`` is set.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from core.schemas import ExperimentResult, TaskEvent

# Clean, high-contrast academic palette
MODE_COLORS = {
    "sequential": "#475569",
    "multiprocessing": "#2563eb",
    "dask": "#d97706",
}
MODE_LABELS = {
    "sequential": "Sequential",
    "multiprocessing": "Multiprocessing",
    "dask": "Dask Distributed",
}
STATUS_COLORS = {
    "completed": "#2563eb",
    "recovered": "#16a34a",
    "failed": "#dc2626",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save_if_requested(fig: plt.Figure, save_path: Optional[Union[str, Path]]) -> None:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220, bbox_inches="tight")


def plot_execution_times(
    modes_or_groups: Mapping[str, float] | Sequence[Dict[str, Any]],
    title: str = "Execution Time Across Execution Modes",
    ylabel: str = "Execution Time (seconds)",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Chart 1: Execution Time of Sequential vs. Multiprocessing vs. Dask.

    Accepts either:
    - A flat dict ``{"sequential": 14.66, "multiprocessing": 9.03, "dask": 12.66}``
    - A grouped list of dicts ``[{"group": "10k", "sequential": ..., "multiprocessing": ..., "dask": ...}, ...]``
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(6.8, 3.8), constrained_layout=True)

    if isinstance(modes_or_groups, Mapping):
        keys = ["sequential", "multiprocessing", "dask"]
        present = [k for k in keys if k in modes_or_groups] or list(modes_or_groups.keys())
        vals = [float(modes_or_groups[k]) for k in present]
        labels = [MODE_LABELS.get(k, k.title()) for k in present]
        colors = [MODE_COLORS.get(k, "#0f172a") for k in present]
        bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor="#1e293b", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max(vals) * 0.02,
                f"{v:.2f}s",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_ylim(0, max(vals) * 1.18 if vals else 1.0)
    else:
        groups = list(modes_or_groups)
        x = np.arange(len(groups))
        modes = ["sequential", "multiprocessing", "dask"]
        width = 0.25
        max_v = 0.0
        for idx, m in enumerate(modes):
            vals = [float(g.get(m, 0.0)) for g in groups]
            max_v = max(max_v, max(vals, default=0.0))
            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                label=MODE_LABELS[m],
                color=MODE_COLORS[m],
                edgecolor="#1e293b",
                linewidth=0.5,
            )
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + max_v * 0.015,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([str(g["group"]) for g in groups])
        ax.set_ylim(0, max_v * 1.2 if max_v > 0 else 1.0)
        ax.legend(frameon=False, loc="upper left")

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    _save_if_requested(fig, save_path)
    return fig


def plot_speedup_and_efficiency(
    worker_counts: Sequence[int],
    speedup_by_mode: Mapping[str, Sequence[float]],
    title: str = "Speedup S(n) and Parallel Efficiency E(n) vs. Workers",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Chart 2: Dual-panel plot of Speedup S(n) (with ideal linear line) and Efficiency E(n) (%)."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), constrained_layout=True)

    workers = [int(w) for w in worker_counts]
    # Left panel: Speedup S(n)
    ax1.plot(workers, workers, linestyle=":", color="#94a3b8", linewidth=1.6, label="Ideal Linear S(n)=n")
    for mode, spds in speedup_by_mode.items():
        color = MODE_COLORS.get(mode, "#0f172a")
        label = MODE_LABELS.get(mode, mode.title())
        ax1.plot(workers, spds, marker="o", linewidth=2.0, color=color, label=label)
        for wx, sy in zip(workers, spds):
            ax1.annotate(f"{sy:.2f}x", (wx, sy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    ax1.set_title("Speedup S(n) = T(1) / T(n)")
    ax1.set_xlabel("Number of Workers (n)")
    ax1.set_ylabel("Speedup (x)")
    ax1.set_xticks(workers)
    ax1.legend(frameon=False, loc="upper left")

    # Right panel: Parallel Efficiency E(n) (%)
    ax2.axhline(100.0, linestyle=":", color="#94a3b8", linewidth=1.6, label="Ideal (100%)")
    for mode, spds in speedup_by_mode.items():
        effs = [(s / w) * 100.0 if w > 0 else 0.0 for s, w in zip(spds, workers)]
        color = MODE_COLORS.get(mode, "#0f172a")
        label = MODE_LABELS.get(mode, mode.title())
        ax2.plot(workers, effs, marker="s", linewidth=2.0, color=color, label=label)
        for wx, ey in zip(workers, effs):
            ax2.annotate(f"{ey:.0f}%", (wx, ey), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    ax2.set_title("Parallel Efficiency E(n) = S(n) / n")
    ax2.set_xlabel("Number of Workers (n)")
    ax2.set_ylabel("Efficiency (%)")
    ax2.set_xticks(workers)
    ax2.set_ylim(0, max(115.0, max((s / w) * 100.0 for spds in speedup_by_mode.values() for s, w in zip(spds, workers)) * 1.15))
    ax2.legend(frameon=False, loc="upper right")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    _save_if_requested(fig, save_path)
    return fig


def plot_chunk_size_impact(
    chunk_sizes: Sequence[int],
    total_times_sec: Sequence[float],
    comm_overhead_sec: Optional[Sequence[float]] = None,
    title: str = "Chunk Size vs. Execution Time & Communication Overhead",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Chart 3: Chunk Size vs. Execution Time (with optional communication overhead breakdown)."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6.8, 3.8), constrained_layout=True)

    labels = [f"{c:,}" for c in chunk_sizes]
    x = np.arange(len(labels))
    totals = [float(t) for t in total_times_sec]

    if comm_overhead_sec is not None:
        comms = [float(c) for c in comm_overhead_sec]
        comps = [max(0.0, t - c) for t, c in zip(totals, comms)]
        ax.bar(x, comps, width=0.5, color="#2563eb", label="Compute Time (s)", edgecolor="#1e293b", linewidth=0.5)
        ax.bar(x, comms, bottom=comps, width=0.5, color="#f59e0b", label="Comm / IPC Overhead (s)", edgecolor="#1e293b", linewidth=0.5)
    else:
        ax.plot(x, totals, marker="o", linewidth=2.2, color="#2563eb", label="Total Time (s)")

    for idx, t in enumerate(totals):
        ax.text(idx, t + max(totals) * 0.025, f"{t:.2f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Highlight optimal chunk size
    best_idx = int(np.argmin(totals))
    ax.annotate(
        f"Optimal ({labels[best_idx]})",
        xy=(best_idx, totals[best_idx]),
        xytext=(best_idx, totals[best_idx] + max(totals) * 0.18),
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#15803d",
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Chunk Size (records per task)")
    ax.set_ylabel("Time (seconds)")
    ax.set_ylim(0, max(totals) * 1.25 if totals else 1.0)
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper right")
    _save_if_requested(fig, save_path)
    return fig


def plot_worker_timeline(
    task_timeline: Sequence[TaskEvent],
    title: str = "Worker Timeline (Task Execution & Recovery Gantt)",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Chart 4: Worker Timeline Gantt Chart showing which worker ran which task and when."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(7.0, 3.8), constrained_layout=True)

    if not task_timeline:
        ax.text(0.5, 0.5, "No TaskEvent timeline data recorded.", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        _save_if_requested(fig, save_path)
        return fig

    workers = sorted({e.worker_id for e in task_timeline})
    y_map = {w: i for i, w in enumerate(workers)}
    t_min = min(e.start_sec for e in task_timeline)

    for ev in task_timeline:
        start = max(0.0, ev.start_sec - t_min)
        dur = max(0.005, ev.end_sec - ev.start_sec)
        color = STATUS_COLORS.get(ev.status, "#2563eb")
        y = y_map[ev.worker_id]
        ax.barh(
            y,
            dur,
            left=start,
            height=0.58,
            color=color,
            edgecolor="#0f172a",
            linewidth=0.5,
            alpha=0.9,
        )
        if dur > 0.04 * max(1e-6, max(e.end_sec for e in task_timeline) - t_min):
            ax.text(
                start + dur / 2.0,
                y,
                ev.task_id.replace("task-", "T"),
                ha="center",
                va="center",
                color="#ffffff",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels(workers)
    ax.invert_yaxis()
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_title(title)

    present_statuses = {e.status for e in task_timeline}
    handles = [
        mpatches.Patch(color=STATUS_COLORS[s], label=s.title())
        for s in ("completed", "recovered", "failed")
        if s in present_statuses
    ]
    if handles:
        ax.legend(handles=handles, frameon=False, loc="upper right", ncol=len(handles))

    _save_if_requested(fig, save_path)
    return fig


def generate_all_charts(
    output_dir: Union[str, Path],
    modes_data: Mapping[str, float] | Sequence[Dict[str, Any]],
    worker_counts: Sequence[int],
    speedup_by_mode: Mapping[str, Sequence[float]],
    chunk_sizes: Sequence[int],
    chunk_times_sec: Sequence[float],
    task_timeline: Sequence[TaskEvent],
    chunk_comm_sec: Optional[Sequence[float]] = None,
) -> Dict[str, str]:
    """Generate and save all 4 required PNG charts and return their file paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        "execution_times": str(out / "chart1_execution_times.png"),
        "speedup_efficiency": str(out / "chart2_speedup_efficiency.png"),
        "chunk_size": str(out / "chart3_chunk_size.png"),
        "worker_timeline": str(out / "chart4_worker_timeline.png"),
    }

    fig1 = plot_execution_times(modes_data, save_path=paths["execution_times"])
    fig2 = plot_speedup_and_efficiency(worker_counts, speedup_by_mode, save_path=paths["speedup_efficiency"])
    fig3 = plot_chunk_size_impact(chunk_sizes, chunk_times_sec, comm_overhead_sec=chunk_comm_sec, save_path=paths["chunk_size"])
    fig4 = plot_worker_timeline(task_timeline, save_path=paths["worker_timeline"])

    for f in (fig1, fig2, fig3, fig4):
        plt.close(f)

    return paths
