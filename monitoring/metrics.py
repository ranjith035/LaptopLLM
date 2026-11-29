"""Telemetry summarization and CSV experiment logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List

import pandas as pd

from monitoring.gpu_monitor import HardwareSnapshot


@dataclass
class TelemetrySummary:
    """Aggregated hardware metrics over a single benchmark run."""

    sample_count: int
    peak_vram_mb: float
    mean_vram_mb: float
    peak_ram_mb: float
    mean_gpu_util_pct: float
    mean_cpu_util_pct: float
    peak_gpu_temp_c: float

    def to_dict(self) -> dict:
        """Convert summary to dictionary."""
        return asdict(self)


def summarize_snapshots(snapshots: Iterable[HardwareSnapshot]) -> TelemetrySummary:
    """Compute peak and mean hardware statistics from collected snapshots."""
    items: List[HardwareSnapshot] = list(snapshots)
    if not items:
        return TelemetrySummary(
            sample_count=0,
            peak_vram_mb=0.0,
            mean_vram_mb=0.0,
            peak_ram_mb=0.0,
            mean_gpu_util_pct=0.0,
            mean_cpu_util_pct=0.0,
            peak_gpu_temp_c=0.0,
        )

    n = len(items)
    return TelemetrySummary(
        sample_count=n,
        peak_vram_mb=round(max(s.vram_used_mb for s in items), 2),
        mean_vram_mb=round(sum(s.vram_used_mb for s in items) / n, 2),
        peak_ram_mb=round(max(s.ram_used_mb for s in items), 2),
        mean_gpu_util_pct=round(sum(s.gpu_util_pct for s in items) / n, 2),
        mean_cpu_util_pct=round(sum(s.cpu_util_pct for s in items) / n, 2),
        peak_gpu_temp_c=round(max(s.gpu_temp_c for s in items), 2),
    )


def append_results_csv(rows: List[dict], csv_path: str | Path) -> Path:
    """Append experiment rows to a CSV file, creating parent directories if needed."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame(rows)
    if path.exists():
        df_existing = pd.read_csv(path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new
    df_combined.to_csv(path, index=False)
    return path
