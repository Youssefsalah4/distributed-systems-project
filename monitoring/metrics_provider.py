"""Sources of system-level samples (CPU and RAM).

A *provider* answers one question: "what do the system metrics look like right now?".
The Monitor depends only on the ``MetricsProvider`` protocol, so the real psutil
provider and the dummy provider are interchangeable.
"""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import Optional, Protocol

import psutil

logger = logging.getLogger(__name__)

_BYTES_PER_MB = 1024 * 1024


@dataclass(frozen=True)
class SystemSample:
    """One reading. ``None`` means "could not be measured" (never a fake zero)."""

    cpu_pct: Optional[float] = None
    ram_mb: Optional[float] = None


class MetricsProvider(Protocol):
    """Anything with a ``sample()`` method can be used by the Monitor."""

    def sample(self) -> SystemSample:
        ...


class PsutilMetricsProvider:
    """Real metrics via psutil.

    * CPU: system-wide utilisation since the previous call (0-100, averaged over cores).
      ``cpu_percent(interval=None)`` never blocks; the first reading after
      construction is meaningful because we "prime" the counter in ``__init__``.
    * RAM: resident memory (RSS) of the target process *plus its children*, so
      ``multiprocessing`` workers are included. Dask workers that run as separate
      processes are only included if they are children of ``pid``.
    """

    def __init__(self, pid: Optional[int] = None, include_children: bool = True) -> None:
        self._root = psutil.Process(pid if pid is not None else os.getpid())
        self._include_children = include_children
        psutil.cpu_percent(interval=None)  # prime the counter

    def sample(self) -> SystemSample:
        return SystemSample(cpu_pct=self._read_cpu(), ram_mb=self._read_ram_mb())

    def _read_cpu(self) -> Optional[float]:
        try:
            return float(psutil.cpu_percent(interval=None))
        except Exception:  # psutil can fail on exotic platforms/containers
            logger.debug("CPU metric unavailable", exc_info=True)
            return None

    def _read_ram_mb(self) -> Optional[float]:
        try:
            processes = [self._root]
            if self._include_children:
                processes += self._root.children(recursive=True)
        except psutil.Error:
            logger.debug("Could not list processes", exc_info=True)
            return None

        total_bytes = 0
        readable = 0
        for proc in processes:
            try:
                total_bytes += proc.memory_info().rss
                readable += 1
            except psutil.Error:  # process ended or access denied: skip it
                continue
        return total_bytes / _BYTES_PER_MB if readable else None


class DummyMetricsProvider:
    """Deterministic fake metrics for tests and for developing before M1 is ready.

    CPU is random inside ``cpu_range``; RAM slowly grows (like a real run) up to
    ``ram_range_mb[1]``. The same ``seed`` always gives the same sequence.
    Not thread-safe: it is called only from the Monitor's sampling thread.
    """

    def __init__(
        self,
        seed: Optional[int] = 0,
        cpu_range: tuple = (20.0, 95.0),
        ram_range_mb: tuple = (200.0, 800.0),
    ) -> None:
        self._rng = random.Random(seed)
        self._cpu_range = cpu_range
        self._ram_min, self._ram_max = ram_range_mb
        self._ram = self._ram_min

    def sample(self) -> SystemSample:
        self._ram = min(self._ram + self._rng.uniform(0.0, 10.0), self._ram_max)
        return SystemSample(cpu_pct=self._rng.uniform(*self._cpu_range), ram_mb=self._ram)
