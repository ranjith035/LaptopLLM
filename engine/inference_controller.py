"""Adaptive inference controller coordinating telemetry, scheduler, and llama.cpp."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from engine.llama_runner import LlamaRunner, RunResult
from monitoring.gpu_monitor import GPUMonitor
from scheduler.gpu_scheduler import GPUScheduler, ScheduleDecision
from scheduler.memory_manager import MemoryManager
from scheduler.prefetch_predictor import PrefetchPredictor


class InferenceController:
    """High-level controller that selects GPU offload and runs inference."""

    def __init__(self, config_path: str | Path = "config/hardware.yaml") -> None:
        self.monitor = GPUMonitor()
        self.memory_manager = MemoryManager(config_path=config_path, monitor=self.monitor)
        cfg = self.memory_manager.config
        hw = cfg.get("hardware", {})
        paths = cfg.get("paths", {})

        self.results_csv = paths.get("results_csv", "experiments/results.csv")
        self.model_path = paths.get("model_path", "")
        self.runner = LlamaRunner(
            bench_exe=paths.get("llama_bench_exe", ""),
            cli_exe=paths.get("llama_cli_exe", ""),
        )
        self.scheduler = GPUScheduler(
            safety_margin_mb=float(hw.get("safety_margin_mb", 600)),
            default_vram_per_layer_mb=float(hw.get("estimated_vram_per_layer_mb", 75.0)),
        )
        self.predictor = PrefetchPredictor()

    def plan_execution(
        self,
        prompt_tokens: int = 512,
        gen_tokens: int = 128,
        context_size: int = 2048,
        model_path: Optional[str | Path] = None,
    ) -> ScheduleDecision:
        """Inspect live hardware headroom and choose an offload + KV strategy."""
        budget = self.memory_manager.get_budget()
        forecast = self.predictor.forecast(
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            context_size=context_size,
        )
        target_model = model_path or self.model_path
        return self.scheduler.recommend(
            free_vram_mb=budget.vram_free_mb,
            results_csv=self.results_csv,
            model_path=target_model,
            kv_cache_mb=forecast.estimated_kv_cache_mb,
            context_size=context_size,
            free_ram_mb=budget.ram_free_mb,
            total_ram_mb=budget.ram_total_mb,
        )

    def run_adaptive_prompt(
        self,
        prompt: str,
        context_size: int = 2048,
        max_tokens: int = 128,
        override_gpu_layers: Optional[int] = None,
    ) -> tuple[ScheduleDecision, RunResult]:
        """Select GPU layers adaptively and execute a prompt via llama-cli."""
        decision = self.plan_execution(prompt_tokens=len(prompt.split()), gen_tokens=max_tokens)
        layers = decision.gpu_layers if override_gpu_layers is None else override_gpu_layers
        result = self.runner.run_prompt(
            model_path=self.model_path,
            prompt=prompt,
            gpu_layers=layers,
            context_size=context_size,
            max_tokens=max_tokens,
        )
        return decision, result

    def close(self) -> None:
        """Release telemetry resources."""
        self.monitor.close()
