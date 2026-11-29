"""Memory manager for reading hardware config and live VRAM/RAM headroom."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml

from monitoring.gpu_monitor import GPUMonitor, HardwareSnapshot


@dataclass
class MemoryBudget:
    """Available memory headroom used by the scheduler."""

    vram_total_mb: float
    vram_free_mb: float
    ram_total_mb: float
    ram_free_mb: float
    safety_margin_mb: float
    estimated_vram_per_layer_mb: float


def load_hardware_config(config_path: str | Path = "config/hardware.yaml") -> Dict[str, Any]:
    """Load YAML hardware and experiment configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class MemoryManager:
    """Tracks hardware limits and live memory availability."""

    def __init__(
        self,
        config_path: str | Path = "config/hardware.yaml",
        monitor: GPUMonitor | None = None,
    ) -> None:
        self.config = load_hardware_config(config_path)
        self.monitor = monitor or GPUMonitor()

    def get_snapshot(self) -> HardwareSnapshot:
        """Return current hardware telemetry snapshot."""
        return self.monitor.sample()

    def get_budget(self) -> MemoryBudget:
        """Compute current VRAM and RAM budget using live telemetry and config."""
        hw = self.config.get("hardware", {})
        snap = self.get_snapshot()
        return MemoryBudget(
            vram_total_mb=snap.vram_total_mb or float(hw.get("vram_total_mb", 4096)),
            vram_free_mb=snap.vram_free_mb,
            ram_total_mb=snap.ram_total_mb or float(hw.get("system_ram_gb", 16)) * 1024.0,
            ram_free_mb=snap.ram_free_mb,
            safety_margin_mb=float(hw.get("safety_margin_mb", 600)),
            estimated_vram_per_layer_mb=float(hw.get("estimated_vram_per_layer_mb", 75.0)),
        )
