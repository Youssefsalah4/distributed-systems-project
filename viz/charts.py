"""Results visualization engine for Member 7 (Spec Section 2C).

Produces the 4 required Matplotlib charts using the backend-agnostic
``matplotlib.figure.Figure`` API (safe for both PyQt6 GUI embedding and headless
PNG export without forcing global pyplot backend overrides):
1. Execution Time Comparison across the 3 modes (Sequential, Multiprocessing, Dask)
2. Speedup S(n) & Parallel Efficiency E(n) vs. Number of Workers
3. Chunk Size vs. Execution Time (with communication overhead)
4. Worker Timeline Gantt Chart (per-task start/end + fault-recovery status)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from core.schemas import TaskEvent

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


def _style_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)


def _save_if_requested(fig: Figure, save_path: Optional[Union[str, Path]]) -> None:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        FigureCanvasAgg(fig)
        fig.savefig(out, dpi=220, bbox_inches="tight")


def plot_execution_times(
    modes_or_groups: Mapping[str, float] | Sequence[Dict[str, Any]],
    title: str = "Execution Time Across Execution Modes",
    ylabel: str = "Execution Time (seconds)",
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Chart 1: Execution Time of Sequential vs. Multiprocessing vs. Dask."""
    fig = Figure(figsize=(6.8, 3.8), constrained_layout=True)
    ax = fig.add_subplot(111)
    _style_axis(ax)

    if not modes_or_groups:
        ax.text(0.5, 0.5, "No execution time data available.", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=12, fontweight="bold")
        _save_if_requested(fig, save_path)
        return fig

    if isinstance(modes_or_groups, Mapping):
        keys = ["sequential", "multiprocessing", "dask"]
        present = [k for k in keys if k in modes_or_groups] or list(modes_or_groups.keys())
        vals = [float(modes_or_groups[k]) for k in present]
        labels = [MODE_LABELS.get(k, str(k).title()) for k in present]
        colors = [MODE_COLORS.get(k, "#0f172a") for k in present]
        max_v = max(vals, default=0.0)
        bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor="#1e293b", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + (max_v * 0.02 if max_v > 0 else 0.02),
                f"{v:.2f}s",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_ylim(0, max_v * 1.18 if max_v > 0 else 1.0)
    else:
        groups = list(modes_or_groups)
        x = np.arange(len(groups))
        modes = ["sequential", "multiprocessing", "dask"]
        width = 0.25
        max_v = max(
            (float(g.get(m, 0.0)) for g in groups for m in modes),
            default=0.0,
        )
        for idx, m in enumerate(modes):
            vals = [float(g.get(m, 0.0)) for g in groups]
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
        ax.set_xticklabels([str(g.get("group", "")) for g in groups])
        ax.set_ylim(0, max_v * 1.2 if max_v > 0 else 1.0)
        ax.legend(frameon=False, loc="upper left")

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=10)
    _save_if_requested(fig, save_path)
    return fig


def plot_speedup_and_efficiency(
    worker_counts: Sequence[int],
    speedup_by_mode: Mapping[str, Sequence[float]],
    title: str = "Speedup S(n) and Parallel Efficiency E(n) vs. Workers",
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Chart 2: Dual-panel plot of Speedup S(n) (with ideal linear line) and Efficiency E(n) (%)."""
    fig = Figure(figsize=(7.2, 3.6), constrained_layout=True)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    _style_axis(ax1)
    _style_axis(ax2)

    workers = [int(w) for w in worker_counts]
    if not workers or not speedup_by_mode:
        ax1.text(0.5, 0.5, "No speedup data available.", ha="center", va="center", transform=ax1.transAxes)
        ax2.text(0.5, 0.5, "No efficiency data available.", ha="center", va="center", transform=ax2.transAxes)
        fig.suptitle(title, fontsize=12.5, fontweight="bold")
        _save_if_requested(fig, save_path)
        return fig

    ax1.plot(workers, workers, linestyle=":", color="#94a3b8", linewidth=1.6, label="Ideal Linear S(n)=n")
    ax2.axhline(100.0, linestyle=":", color="#94a3b8", linewidth=1.6, label="Ideal (100%)")

    max_eff = 100.0
    for mode, spds in speedup_by_mode.items():
        n_pts = min(len(workers), len(spds))
        w_sub = workers[:n_pts]
        s_sub = [float(s) for s in spds[:n_pts]]
        if not w_sub:
            continue
        color = MODE_COLORS.get(mode, "#0f172a")
        label = MODE_LABELS.get(mode, str(mode).title())

        ax1.plot(w_sub, s_sub, marker="o", linewidth=2.0, color=color, label=label)
        for wx, sy in zip(w_sub, s_sub):
            ax1.annotate(f"{sy:.2f}x", (wx, sy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

        effs = [(s / w) * 100.0 if w > 0 else 0.0 for s, w in zip(s_sub, w_sub)]
        max_eff = max(max_eff, max(effs, default=0.0))
        ax2.plot(w_sub, effs, marker="s", linewidth=2.0, color=color, label=label)
        for wx, ey in zip(w_sub, effs):
            ax2.annotate(f"{ey:.0f}%", (wx, ey), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    ax1.set_title("Speedup S(n) = T(1) / T(n)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of Workers (n)", fontsize=10)
    ax1.set_ylabel("Speedup (x)", fontsize=10)
    ax1.set_xticks(workers)
    ax1.legend(frameon=False, loc="upper left", fontsize=9)

    ax2.set_title("Parallel Efficiency E(n) = S(n) / n", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Number of Workers (n)", fontsize=10)
    ax2.set_ylabel("Efficiency (%)", fontsize=10)
    ax2.set_xticks(workers)
    ax2.set_ylim(0, max(115.0, max_eff * 1.15))
    ax2.legend(frameon=False, loc="upper right", fontsize=9)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    _save_if_requested(fig, save_path)
    return fig


def plot_chunk_size_impact(
    chunk_sizes: Sequence[int],
    total_times_sec: Sequence[float],
    comm_overhead_sec: Optional[Sequence[float]] = None,
    title: str = "Chunk Size vs. Execution Time & Communication Overhead",
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Chart 3: Chunk Size vs. Execution Time (with optional communication overhead breakdown)."""
    fig = Figure(figsize=(6.8, 3.8), constrained_layout=True)
    ax = fig.add_subplot(111)
    _style_axis(ax)

    n_pts = min(len(chunk_sizes), len(total_times_sec))
    if n_pts == 0:
        ax.text(0.5, 0.5, "No chunk-size benchmark data available.", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=12, fontweight="bold")
        _save_if_requested(fig, save_path)
        return fig

    labels = [f"{int(c):,}" for c in chunk_sizes[:n_pts]]
    x = np.arange(n_pts)
    totals = [float(t) for t in total_times_sec[:n_pts]]
    max_t = max(totals, default=0.0)

    if comm_overhead_sec is not None and len(comm_overhead_sec) >= n_pts:
        comms = [float(c) for c in comm_overhead_sec[:n_pts]]
        comps = [max(0.0, t - c) for t, c in zip(totals, comms)]
        ax.bar(x, comps, width=0.5, color="#2563eb", label="Compute Time (s)", edgecolor="#1e293b", linewidth=0.5)
        ax.bar(x, comms, bottom=comps, width=0.5, color="#f59e0b", label="Comm / IPC Overhead (s)", edgecolor="#1e293b", linewidth=0.5)
    else:
        ax.plot(x, totals, marker="o", linewidth=2.2, color="#2563eb", label="Total Time (s)")

    for idx, t in enumerate(totals):
        ax.text(idx, t + (max_t * 0.025 if max_t > 0 else 0.02), f"{t:.2f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    best_idx = int(np.argmin(totals))
    ax.annotate(
        f"Optimal ({labels[best_idx]})",
        xy=(best_idx, totals[best_idx]),
        xytext=(best_idx, totals[best_idx] + (max_t * 0.18 if max_t > 0 else 0.2)),
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#15803d",
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Chunk Size (records per task)", fontsize=10)
    ax.set_ylabel("Time (seconds)", fontsize=10)
    ax.set_ylim(0, max_t * 1.25 if max_t > 0 else 1.0)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _save_if_requested(fig, save_path)
    return fig


def plot_worker_timeline(
    task_timeline: Sequence[TaskEvent],
    title: str = "Worker Timeline (Task Execution & Recovery Gantt)",
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Chart 4: Worker Timeline Gantt Chart showing which worker ran which task and when."""
    fig = Figure(figsize=(7.0, 3.8), constrained_layout=True)
    ax = fig.add_subplot(111)
    _style_axis(ax)

    if not task_timeline:
        ax.text(0.5, 0.5, "No TaskEvent timeline data recorded.", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=12, fontweight="bold")
        _save_if_requested(fig, save_path)
        return fig

    workers = sorted({e.worker_id for e in task_timeline})
    y_map = {w: i for i, w in enumerate(workers)}
    t_min = min(e.start_sec for e in task_timeline)
    total_span = max(1e-6, max(e.end_sec for e in task_timeline) - t_min)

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
        if dur > 0.04 * total_span:
            ax.text(
                start + dur / 2.0,
                y,
                str(ev.task_id).replace("task-", "T"),
                ha="center",
                va="center",
                color="#ffffff",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels(workers)
    ax.invert_yaxis()
    ax.set_xlabel("Elapsed Time (seconds)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")

    present_statuses = {e.status for e in task_timeline}
    handles = [
        mpatches.Patch(color=STATUS_COLORS[s], label=s.title())
        for s in ("completed", "recovered", "failed")
        if s in present_statuses
    ]
    if handles:
        ax.legend(handles=handles, frameon=False, loc="upper right", ncol=len(handles), fontsize=9)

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

    plot_execution_times(modes_data, save_path=paths["execution_times"])
    plot_speedup_and_efficiency(worker_counts, speedup_by_mode, save_path=paths["speedup_efficiency"])
    plot_chunk_size_impact(chunk_sizes, chunk_times_sec, comm_overhead_sec=chunk_comm_sec, save_path=paths["chunk_size"])
    plot_worker_timeline(task_timeline, save_path=paths["worker_timeline"])

    return paths
