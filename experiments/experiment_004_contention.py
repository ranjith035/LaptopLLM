"""Experiment 004: Phase 2 live contention & context-aware scheduling benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from engine.benchmark import run_single_benchmark
from engine.llama_runner import LlamaRunner
from monitoring.gpu_monitor import GPUMonitor
from monitoring.metrics import append_results_csv
from scheduler.gpu_scheduler import GPUScheduler
from scheduler.memory_manager import load_hardware_config
from scheduler.prefetch_predictor import PrefetchPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 004 contention benchmark.")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument(
        "--reserved-vram-mb",
        type=float,
        nargs="+",
        default=[0.0, 1000.0, 1800.0],
        help="Simulated background VRAM contention levels in MiB.",
    )
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    hw = cfg["hardware"]
    paths = cfg["paths"]
    model_path = paths["model_7b_path"]

    monitor = GPUMonitor()
    runner = LlamaRunner(bench_exe=paths["llama_bench_exe"], cli_exe=paths.get("llama_cli_exe"))
    scheduler = GPUScheduler(
        safety_margin_mb=float(hw.get("safety_margin_mb", 600)),
        default_vram_per_layer_mb=float(hw.get("estimated_vram_per_layer_mb", 43.6)),
    )
    predictor = PrefetchPredictor()

    rows = []
    try:
        snap = monitor.sample()
        base_free = snap.vram_free_mb if monitor.nvml_available else float(hw["vram_total_mb"])
        forecast = predictor.forecast(prompt_tokens=512, gen_tokens=128, context_size=2048)

        for reserved in args.reserved_vram_mb:
            effective_free = max(0.0, base_free - reserved)
            decision = scheduler.recommend(
                free_vram_mb=effective_free,
                model_path=model_path,
                kv_cache_mb=forecast.estimated_kv_cache_mb,
                context_size=2048,
                free_ram_mb=snap.ram_free_mb,
                total_ram_mb=snap.ram_total_mb,
            )
            print(
                f"Contention={reserved:.0f} MiB -> effective_free={effective_free:.0f} MiB | "
                f"adaptive ngl={decision.gpu_layers}, kv={decision.kv_type}, fa={decision.flash_attn}"
            )
            rec = run_single_benchmark(
                runner=runner,
                monitor=monitor,
                model_path=model_path,
                gpu_layers=decision.gpu_layers,
                prompt_tokens=512,
                gen_tokens=128,
                repetitions=2,
                cache_type_k=decision.kv_type,
                cache_type_v=decision.kv_type,
                flash_attn=decision.flash_attn,
            )
            row = rec.to_dict()
            row["reserved_vram_mb"] = reserved
            row["effective_free_vram_mb"] = effective_free
            row["kv_type"] = decision.kv_type
            row["flash_attn"] = decision.flash_attn
            rows.append(row)
            print(
                f"  pp={rec.prompt_tok_s} tok/s | tg={rec.gen_tok_s} tok/s | "
                f"peak_vram={rec.peak_vram_mb} MiB"
            )
            time.sleep(3)

        out = append_results_csv(rows, "experiments/results_contention.csv")
        print(f"Saved {len(rows)} records to {Path(out)}")
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
