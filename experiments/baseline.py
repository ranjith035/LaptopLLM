"""Experiment 001 Step 1: CPU-only baseline benchmark (-ngl 0)."""

from __future__ import annotations

import argparse
from pathlib import Path

from engine.benchmark import run_single_benchmark
from engine.llama_runner import LlamaRunner
from monitoring.gpu_monitor import GPUMonitor
from monitoring.metrics import append_results_csv
from scheduler.memory_manager import load_hardware_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CPU-only baseline (-ngl 0).")
    parser.add_argument("--config", default="config/hardware.yaml", help="Path to hardware.yaml")
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    paths = cfg["paths"]
    defaults = cfg["inference_defaults"]
    exp = cfg["experiment_001"]

    monitor = GPUMonitor()
    runner = LlamaRunner(bench_exe=paths["llama_bench_exe"], cli_exe=paths.get("llama_cli_exe"))
    try:
        print("Running CPU-only baseline (-ngl 0)...")
        record = run_single_benchmark(
            runner=runner,
            monitor=monitor,
            model_path=paths["model_path"],
            gpu_layers=0,
            prompt_tokens=int(defaults["prompt_tokens"]),
            gen_tokens=int(defaults["gen_tokens"]),
            repetitions=int(defaults["repetitions"]),
            sample_interval_sec=float(exp.get("sample_interval_sec", 0.5)),
        )
        out = append_results_csv([record.to_dict()], paths["results_csv"])
        print(
            f"Baseline complete: status={record.status}, "
            f"pp={record.prompt_tok_s} tok/s, tg={record.gen_tok_s} tok/s -> {Path(out)}"
        )
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
