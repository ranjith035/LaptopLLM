"""GPU and system memory telemetry using NVML (nvidia-ml-py) and psutil."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
import time
from typing import List, Optional

import psutil

try:
    import pynvml  # provided by nvidia-ml-py
except ImportError:  # pragma: no cover - optional at import time
    pynvml = None


@dataclass
class HardwareSnapshot:
    """Single point-in-time hardware telemetry sample."""

    timestamp: float
    gpu_name: str
    vram_total_mb: float
    vram_used_mb: float
    vram_free_mb: float
    gpu_util_pct: float
    gpu_temp_c: float
    ram_total_mb: float
    ram_used_mb: float
    ram_free_mb: float
    cpu_util_pct: float

    def to_dict(self) -> dict:
        """Convert snapshot to a plain dictionary."""
        return asdict(self)


class GPUMonitor:
    """Reads NVIDIA GPU telemetry via NVML and CPU/RAM telemetry via psutil."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._nvml_ready = False
        self._handle = None
        self._gpu_name = "Unavailable"
        self._init_nvml()

    def _init_nvml(self) -> None:
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            raw_name = pynvml.nvmlDeviceGetName(self._handle)
            self._gpu_name = (
                raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            )
            self._nvml_ready = True
        except Exception:
            self._nvml_ready = False
            self._handle = None

    @property
    def nvml_available(self) -> bool:
        """Return True if NVML initialized successfully."""
        return self._nvml_ready

    def sample(self) -> HardwareSnapshot:
        """Collect a single GPU, CPU, and RAM telemetry snapshot."""
        vm = psutil.virtual_memory()
        ram_total_mb = vm.total / (1024 * 1024)
        ram_used_mb = vm.used / (1024 * 1024)
        ram_free_mb = vm.available / (1024 * 1024)
        cpu_util_pct = float(psutil.cpu_percent(interval=None))

        vram_total_mb = 0.0
        vram_used_mb = 0.0
        vram_free_mb = 0.0
        gpu_util_pct = 0.0
        gpu_temp_c = 0.0

        if self._nvml_ready and self._handle is not None and pynvml is not None:
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                vram_total_mb = mem.total / (1024 * 1024)
                vram_used_mb = mem.used / (1024 * 1024)
                vram_free_mb = mem.free / (1024 * 1024)
            except Exception:
                pass
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                gpu_util_pct = float(util.gpu)
            except Exception:
                pass
            try:
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._handle, pynvml.NVML_TEMPERATURE_GPU
                )
                gpu_temp_c = float(temp)
            except Exception:
                pass

        return HardwareSnapshot(
            timestamp=time.time(),
            gpu_name=self._gpu_name,
            vram_total_mb=round(vram_total_mb, 2),
            vram_used_mb=round(vram_used_mb, 2),
            vram_free_mb=round(vram_free_mb, 2),
            gpu_util_pct=round(gpu_util_pct, 2),
            gpu_temp_c=round(gpu_temp_c, 2),
            ram_total_mb=round(ram_total_mb, 2),
            ram_used_mb=round(ram_used_mb, 2),
            ram_free_mb=round(ram_free_mb, 2),
            cpu_util_pct=round(cpu_util_pct, 2),
        )

    def close(self) -> None:
        """Shut down NVML cleanly if initialized."""
        if self._nvml_ready and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            finally:
                self._nvml_ready = False
                self._handle = None


class TelemetrySampler:
    """Background polling sampler for capturing telemetry during an inference run."""

    def __init__(self, monitor: GPUMonitor, interval_sec: float = 0.5) -> None:
        self.monitor = monitor
        self.interval_sec = interval_sec
        self._samples: List[HardwareSnapshot] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start background telemetry collection."""
        self._samples.clear()
        self._stop_event.clear()
        # Prime psutil cpu_percent so subsequent non-blocking calls are accurate.
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._samples.append(self.monitor.sample())
            except Exception:
                pass
            self._stop_event.wait(self.interval_sec)

    def stop(self) -> List[HardwareSnapshot]:
        """Stop background collection and return all collected snapshots."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return list(self._samples)
