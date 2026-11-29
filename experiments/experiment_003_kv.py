"""Experiment 003: KV-cache quantization sweep (f16 vs q8_0 vs q4_0) on 7B."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from engine.benchmark import run_single_benchmark
from engine.llama_runner import LlamaRunner
from monitoring.gpu_monitor import GPUMonitor
from monitoring.metrics import append_results_csv
from scheduler.memory_manager import load_hardware_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 003 KV-cache sweep.")
    parser.add_argument("--config", default="config/hardware.yaml", help="Path to hardware.yaml")
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    paths = cfg["paths"]
    exp = cfg["experiment_003"]

    kv_types = list(exp["kv_types"])
    layers_sweep = [int(x) for x in exp["layers_sweep"]]
    prompt_tokens = int(exp.get("prompt_tokens", 2048))
    gen_tokens = int(exp.get("gen_tokens", 128))
    repetitions = int(exp.get("repetitions", 2))
    flash_attn = bool(exp.get("flash_attn", True))
    cooldown = float(exp.get("cooldown_sec", 5))
    sample_interval = float(exp.get("sample_interval_sec", 0.5))

    monitor = GPUMonitor()
    runner = LlamaRunner(bench_exe=paths["llama_bench_exe"], cli_exe=paths.get("llama_cli_exe"))
    rows = []
    total = len(kv_types) * len(layers_sweep)
    idx = 0

    try:
        for kv in kv_types:
            for ngl in layers_sweep:
                idx += 1
                print(f"[{idx}/{total}] Testing kv={kv}, gpu_layers={ngl}, p={prompt_tokens}...")
                rec = run_single_benchmark(
                    runner=runner,
                    monitor=monitor,
                    model_path=paths["model_7b_path"],
                    gpu_layers=ngl,
                    prompt_tokens=prompt_tokens,
                    gen_tokens=gen_tokens,
                    repetitions=repetitions,
                    sample_interval_sec=sample_interval,
                    cache_type_k=kv,
                    cache_type_v=kv,
                    flash_attn=flash_attn,
                )
                row = rec.to_dict()
                row["kv_type"] = kv
                row["flash_attn"] = flash_attn
                rows.append(row)
                print(
                    f"  status={rec.status} | pp={rec.prompt_tok_s} tok/s | "
                    f"tg={rec.gen_tok_s} tok/s | peak_vram={rec.peak_vram_mb} MiB"
                )
                if idx < total and cooldown > 0:
                    time.sleep(cooldown)

        out = append_results_csv(rows, paths["results_kv_csv"])
        print(f"Saved {len(rows)} records to {Path(out)}")
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
