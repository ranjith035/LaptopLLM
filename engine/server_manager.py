"""Adaptive llama-server.exe manager exposing an OpenAI-compatible local endpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time
from typing import List, Optional

import requests

from monitoring.gpu_monitor import GPUMonitor
from scheduler.gpu_scheduler import GPUScheduler, ScheduleDecision
from scheduler.memory_manager import MemoryManager
from scheduler.prefetch_predictor import PrefetchPredictor


def build_server_command(
    server_exe: str | Path,
    model_path: str | Path,
    decision: ScheduleDecision,
    context_size: int = 2048,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> List[str]:
    """Build llama-server.exe command line from an adaptive ScheduleDecision."""
    cmd = [
        str(server_exe),
        "-m",
        str(model_path),
        "-c",
        str(context_size),
        "-ngl",
        str(decision.gpu_layers),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if decision.kv_type and decision.kv_type != "f16":
        cmd.extend(["-ctk", decision.kv_type, "-ctv", decision.kv_type])
    if decision.flash_attn:
        cmd.extend(["-fa", "on"])
    return cmd


class AdaptiveServerManager:
    """Plans hardware-aware execution and manages the llama-server.exe process."""

    def __init__(self, config_path: str | Path = "config/hardware.yaml") -> None:
        self.monitor = GPUMonitor()
        self.memory_manager = MemoryManager(config_path=config_path, monitor=self.monitor)
        cfg = self.memory_manager.config
        hw = cfg.get("hardware", {})
        paths = cfg.get("paths", {})

        self.server_exe = Path(paths.get("llama_server_exe", ""))
        self.default_model = paths.get("model_path", "")
        self.model_7b = paths.get("model_7b_path", "")
        self.scheduler = GPUScheduler(
            safety_margin_mb=float(hw.get("safety_margin_mb", 600)),
            default_vram_per_layer_mb=float(hw.get("estimated_vram_per_layer_mb", 43.6)),
        )
        self.predictor = PrefetchPredictor()
        self._proc: Optional[subprocess.Popen] = None

    def plan(
        self,
        model_path: str | Path,
        context_size: int = 2048,
    ) -> ScheduleDecision:
        """Compute adaptive GPU-layer and KV-cache settings for the server."""
        budget = self.memory_manager.get_budget()
        forecast = self.predictor.forecast(
            prompt_tokens=context_size // 2,
            gen_tokens=256,
            context_size=context_size,
        )
        return self.scheduler.recommend(
            free_vram_mb=budget.vram_free_mb,
            model_path=model_path,
            kv_cache_mb=forecast.estimated_kv_cache_mb,
            context_size=context_size,
            free_ram_mb=budget.ram_free_mb,
            total_ram_mb=budget.ram_total_mb,
        )

    def start(
        self,
        model_path: str | Path,
        context_size: int = 2048,
        host: str = "127.0.0.1",
        port: int = 8080,
        wait_health_sec: float = 30.0,
    ) -> ScheduleDecision:
        """Start llama-server.exe with adaptive settings and wait for /health."""
        if not self.server_exe.exists():
            raise FileNotFoundError(f"llama-server.exe not found: {self.server_exe}")
        model = Path(model_path)
        if not model.exists():
            raise FileNotFoundError(f"Model not found: {model}")

        decision = self.plan(model_path=model, context_size=context_size)
        cmd = build_server_command(
            server_exe=self.server_exe,
            model_path=model,
            decision=decision,
            context_size=context_size,
            host=host,
            port=port,
        )
        self._proc = subprocess.Popen(cmd)
        self._wait_until_healthy(host=host, port=port, timeout_sec=wait_health_sec)
        return decision

    def _wait_until_healthy(self, host: str, port: int, timeout_sec: float) -> None:
        url = f"http://{host}:{port}/health"
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
            try:
                resp = requests.get(url, timeout=1.0)
                if resp.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server did not become healthy at {url} within {timeout_sec}s")

    def stop(self) -> None:
        """Terminate llama-server.exe and close telemetry."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        self.monitor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch adaptive llama-server.exe.")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--model", choices=["3b", "7b"], default="7b")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    mgr = AdaptiveServerManager(config_path=args.config)
    model_path = mgr.model_7b if args.model == "7b" else mgr.default_model
    try:
        decision = mgr.start(
            model_path=model_path,
            context_size=args.context,
            host=args.host,
            port=args.port,
        )
        print(
            f"LaptopLLM server ready at http://{args.host}:{args.port}/v1 "
            f"(ngl={decision.gpu_layers}, kv={decision.kv_type}, fa={decision.flash_attn})"
        )
        print("Press Ctrl+C to stop.")
        while mgr._proc is not None and mgr._proc.poll() is None:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        mgr.stop()


if __name__ == "__main__":
    main()
