"""Experiment 002: 7B model hybrid offload sweep (0, 8, 12, 16, 20, 24, 99)."""

from __future__ import annotations

import argparse

from experiments.offload_sweep import run_offload_sweep
from scheduler.memory_manager import load_hardware_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 002 (7B GPU offload sweep).")
    parser.add_argument("--config", default="config/hardware.yaml", help="Path to hardware.yaml")
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    paths = cfg["paths"]
    exp = cfg["experiment_002"]
    run_offload_sweep(
        cfg=cfg,
        model_path=paths["model_7b_path"],
        layers_sweep=[int(x) for x in exp["layers_sweep"]],
        results_csv=paths["results_7b_csv"],
        sample_interval_sec=float(exp.get("sample_interval_sec", 0.5)),
        cooldown_sec=float(exp.get("cooldown_sec", 5)),
    )


if __name__ == "__main__":
    main()
