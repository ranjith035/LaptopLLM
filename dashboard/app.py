"""LaptopLLM Telemetry, Benchmark & Adaptive Scheduler Dashboard."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from monitoring.gpu_monitor import GPUMonitor
from scheduler.gpu_scheduler import GPUScheduler
from scheduler.memory_manager import load_hardware_config

st.set_page_config(page_title="LaptopLLM Research Dashboard", layout="wide")
st.title("LaptopLLM: Adaptive Inference & Telemetry")
st.caption("Windows 11 · GTX 1650 Max-Q (4GB VRAM) · 16GB System RAM · llama.cpp")

CONFIG_PATH = ROOT_DIR / "config" / "hardware.yaml"
cfg = load_hardware_config(CONFIG_PATH)
hw = cfg.get("hardware", {})
paths = cfg.get("paths", {})
results_csv = ROOT_DIR / paths.get("results_csv", "experiments/results.csv")

monitor = GPUMonitor()
snap = monitor.sample()

# Live Telemetry Row
st.subheader("1. Live Hardware Telemetry")
col1, col2, col3, col4 = st.columns(4)
col1.metric("GPU", snap.gpu_name if monitor.nvml_available else "NVML Unavailable")
col2.metric("VRAM Used / Total", f"{snap.vram_used_mb:.0f} / {snap.vram_total_mb:.0f} MiB")
col3.metric("RAM Used / Total", f"{snap.ram_used_mb:.0f} / {snap.ram_total_mb:.0f} MiB")
col4.metric("GPU Temp / CPU %", f"{snap.gpu_temp_c:.0f} °C / {snap.cpu_util_pct:.0f}%")

# Adaptive Scheduler Recommendation
st.subheader("2. Adaptive Scheduler Recommendation")
scheduler = GPUScheduler(
    safety_margin_mb=float(hw.get("safety_margin_mb", 600)),
    default_vram_per_layer_mb=float(hw.get("estimated_vram_per_layer_mb", 75.0)),
)
free_vram = snap.vram_free_mb if monitor.nvml_available else float(hw.get("vram_total_mb", 4096))
decision = scheduler.recommend(free_vram_mb=free_vram, results_csv=results_csv)

scol1, scol2, scol3 = st.columns(3)
scol1.metric("Recommended GPU Layers", decision.gpu_layers)
scol2.metric("Execution Strategy", decision.strategy)
scol3.metric("Usable VRAM Budget", f"{decision.usable_vram_mb:.0f} MiB")
st.info(decision.reason)

# Experiment Results Viewer
st.subheader("3. GPU Offload Sweep Results")
exp_choice = st.radio(
    "Select Experiment Dataset",
    [
        "Experiment 001 (Qwen 2.5 3B)",
        "Experiment 002 (Qwen 2.5 7B)",
        "Experiment 003 (KV Cache)",
    ],
    horizontal=True,
)
if exp_choice.startswith("Experiment 001"):
    active_csv = results_csv
    run_hint = "python -m experiments.offload_sweep"
elif exp_choice.startswith("Experiment 002"):
    active_csv = ROOT_DIR / paths.get("results_7b_csv", "experiments/results_7b.csv")
    run_hint = "python -m experiments.experiment_002_7b"
else:
    active_csv = ROOT_DIR / paths.get("results_kv_csv", "experiments/results_kv.csv")
    run_hint = "python -m experiments.experiment_003_kv"

if active_csv.exists():
    df = pd.read_csv(active_csv)
    st.dataframe(df, use_container_width=True)

    ok_df = df[df["status"] == "ok"]
    if not ok_df.empty:
        grouped = (
            ok_df.groupby("gpu_layers", as_index=False)[
                ["prompt_tok_s", "gen_tok_s", "peak_vram_mb", "peak_gpu_temp_c"]
            ]
            .median()
            .sort_values("gpu_layers")
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Median Throughput (tok/s) vs GPU Layers**")
            st.bar_chart(grouped.set_index("gpu_layers")[["prompt_tok_s", "gen_tok_s"]])
        with c2:
            st.markdown("**Peak VRAM (MiB) vs GPU Layers**")
            st.line_chart(grouped.set_index("gpu_layers")[["peak_vram_mb"]])
else:
    st.warning(
        f"No benchmark results found at `{active_csv}`. "
        f"Run `{run_hint}` after downloading the model."
    )

monitor.close()
