"""Head-to-head comparison: LaptopLLM adaptive scheduler vs static llama.cpp (-ngl 99)."""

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


def compare_model(
    label: str,
    model_path: str,
    cfg: dict,
    runner: LlamaRunner,
    monitor: GPUMonitor,
    scheduler: GPUScheduler,
    predictor: PrefetchPredictor,
) -> list[dict]:
    """Benchmark static (-ngl 99) vs adaptive LaptopLLM on one model."""
    defaults = cfg["inference_defaults"]
    prompt_tokens = int(defaults["prompt_tokens"])
    gen_tokens = int(defaults["gen_tokens"])
    repetitions = int(defaults["repetitions"])

    snap = monitor.sample()
    free_vram = snap.vram_free_mb if monitor.nvml_available else float(cfg["hardware"]["vram_total_mb"])
    forecast = predictor.forecast(prompt_tokens=prompt_tokens, gen_tokens=gen_tokens)
    decision = scheduler.recommend(
        free_vram_mb=free_vram,
        model_path=model_path,
        kv_cache_mb=forecast.estimated_kv_cache_mb,
    )

    print(f"\n=== {label} ({Path(model_path).name}) ===")
    print(f"Adaptive decision: ngl={decision.gpu_layers} ({decision.strategy}) -> {decision.reason}")

    rows = []
    for mode, ngl in [("static_ngl99", 99), ("laptop_llm_adaptive", decision.gpu_layers)]:
        print(f"  Running {mode} (ngl={ngl})...")
        rec = run_single_benchmark(
            runner=runner,
            monitor=monitor,
            model_path=model_path,
            gpu_layers=ngl,
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            repetitions=repetitions,
        )
        row = rec.to_dict()
        row["model"] = label
        row["mode"] = mode
        rows.append(row)
        print(
            f"    pp={rec.prompt_tok_s} tok/s | tg={rec.gen_tok_s} tok/s | "
            f"peak_vram={rec.peak_vram_mb} MiB"
        )
        time.sleep(3)

    static_tg = rows[0]["gen_tok_s"]
    adapt_tg = rows[1]["gen_tok_s"]
    if static_tg > 0:
        pct = ((adapt_tg - static_tg) / static_tg) * 100.0
        print(f"  Decode delta (adaptive vs static): {pct:+.1f}%")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LaptopLLM adaptive vs static -ngl 99.")
    parser.add_argument("--config", default="config/hardware.yaml", help="Path to hardware.yaml")
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    hw = cfg["hardware"]
    paths = cfg["paths"]

    monitor = GPUMonitor()
    runner = LlamaRunner(bench_exe=paths["llama_bench_exe"], cli_exe=paths.get("llama_cli_exe"))
    scheduler = GPUScheduler(
        safety_margin_mb=float(hw.get("safety_margin_mb", 600)),
        default_vram_per_layer_mb=float(hw.get("estimated_vram_per_layer_mb", 43.6)),
    )
    predictor = PrefetchPredictor()

    all_rows: list[dict] = []
    try:
        candidates = [
            ("Qwen2.5-3B-Q4", paths.get("model_path")),
            ("Qwen2.5-7B-Q4", paths.get("model_7b_path")),
        ]
        for label, mpath in candidates:
            if mpath and Path(mpath).exists():
                all_rows.extend(
                    compare_model(label, mpath, cfg, runner, monitor, scheduler, predictor)
                )

        if all_rows:
            out = append_results_csv(all_rows, "experiments/comparison.csv")
            print(f"\nSaved comparison results to {out}")
        else:
            print("No model files found to benchmark.")
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
