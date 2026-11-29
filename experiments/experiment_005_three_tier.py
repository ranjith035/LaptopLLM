"""Experiment 005: Three-tier memory hierarchy (VRAM <-> RAM <-> NVMe SSD via mmap)."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 005 three-tier mmap benchmark.")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--model", choices=["7b", "14b"], default="7b")
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    hw = cfg["hardware"]
    paths = cfg["paths"]
    model_path = paths["model_14b_path"] if args.model == "14b" else paths["model_7b_path"]
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Download it or use --model 7b."
        )

    monitor = GPUMonitor()
    runner = LlamaRunner(bench_exe=paths["llama_bench_exe"], cli_exe=paths.get("llama_cli_exe"))
    scheduler = GPUScheduler(
        safety_margin_mb=float(hw.get("safety_margin_mb", 600)),
        default_vram_per_layer_mb=float(hw.get("estimated_vram_per_layer_mb", 43.6)),
    )

    rows = []
    try:
        snap = monitor.sample()
        free_vram = snap.vram_free_mb if monitor.nvml_available else float(hw["vram_total_mb"])
        decision = scheduler.recommend(free_vram_mb=free_vram, model_path=model_path)
        print(
            f"Model={args.model} | adaptive ngl={decision.gpu_layers} | "
            f"free_ram={snap.ram_free_mb:.0f} MiB"
        )

        for mode in ("mmap", "none"):
            print(f"Testing load_mode={mode} (ngl={decision.gpu_layers})...")
            rec = run_single_benchmark(
                runner=runner,
                monitor=monitor,
                model_path=model_path,
                gpu_layers=decision.gpu_layers,
                prompt_tokens=512,
                gen_tokens=128,
                repetitions=2,
                load_mode=mode,
            )
            row = rec.to_dict()
            row["model"] = args.model
            row["load_mode"] = mode
            rows.append(row)
            print(
                f"  status={rec.status} | pp={rec.prompt_tok_s} tok/s | "
                f"tg={rec.gen_tok_s} tok/s | peak_ram={rec.peak_ram_mb} MiB | "
                f"peak_vram={rec.peak_vram_mb} MiB"
            )
            time.sleep(3)

        out = append_results_csv(rows, "experiments/results_three_tier.csv")
        print(f"Saved {len(rows)} records to {Path(out)}")
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
