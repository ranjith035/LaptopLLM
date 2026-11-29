"""Adaptive GPU layer scheduler for constrained 4GB VRAM laptops."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class ScheduleDecision:
    """Result of an adaptive CPU/GPU offload decision."""

    gpu_layers: int
    strategy: str  # "cpu", "hybrid", or "gpu-heavy"
    usable_vram_mb: float
    reason: str
    estimated_vram_per_layer_mb: float = 0.0
    kv_type: str = "f16"
    flash_attn: bool = False
    ram_pressure_warning: bool = False


def choose_kv_policy(
    context_size: int,
    free_vram_mb: float,
    model_size_mb: float = 0.0,
) -> tuple[str, bool]:
    """Select KV-cache precision and Flash Attention based on context & VRAM headroom.

    Experiment 003 showed that q8_0 + Flash Attention reduces VRAM pressure and
    recovers +7.9% prompt prefill speed when operating near the 4 GB VRAM ceiling.
    """
    if context_size >= 4096 or (
        context_size >= 2048 and (free_vram_mb < 3500.0 or model_size_mb >= 3000.0)
    ):
        return "q8_0", True
    return "f16", False


def estimate_vram_per_layer_mb(
    model_size_mb: float,
    total_layers: Optional[int] = None,
) -> tuple[float, int]:
    """Estimate per-layer VRAM footprint and layer count from GGUF file size.

    Calibrated on GTX 1650 Max-Q measurements (Qwen 2.5 3B ~44 MiB/layer,
    Qwen 2.5 7B ~129 MiB/layer).
    """
    if model_size_mb <= 0:
        raise ValueError("model_size_mb must be positive")

    inferred_layers = total_layers
    if inferred_layers is None:
        inferred_layers = 36 if model_size_mb < 3000.0 else 28

    per_layer_mb = (model_size_mb * 0.90) / inferred_layers
    return round(per_layer_mb, 2), inferred_layers


def choose_gpu_layers(
    free_vram_mb: float,
    estimated_vram_per_layer_mb: float,
    safety_margin_mb: float = 600.0,
    max_layers: Optional[int] = None,
) -> int:
    """Compute safe number of transformer layers to offload to GPU.

    Parameters
    ----------
    free_vram_mb:
        Currently available GPU VRAM in MiB.
    estimated_vram_per_layer_mb:
        Estimated VRAM footprint per transformer layer (weights + KV slice).
    safety_margin_mb:
        Reserved VRAM buffer for display, CUDA context, and compute workspace.
    max_layers:
        Optional upper bound (e.g. total layers in the model).
    """
    if estimated_vram_per_layer_mb <= 0:
        raise ValueError("estimated_vram_per_layer_mb must be positive")

    usable = free_vram_mb - safety_margin_mb
    if usable <= 0:
        return 0

    layers = max(0, int(usable / estimated_vram_per_layer_mb))
    if max_layers is not None:
        layers = min(layers, max_layers)
    return layers


def classify_strategy(gpu_layers: int, max_layers: int = 36) -> str:
    """Classify execution strategy from selected GPU layer count."""
    if gpu_layers <= 0:
        return "cpu"
    if gpu_layers >= max(1, int(max_layers * 0.75)):
        return "gpu-heavy"
    return "hybrid"


class GPUScheduler:
    """Selects GPU layer count using live VRAM headroom and optional benchmark history."""

    def __init__(
        self,
        safety_margin_mb: float = 600.0,
        default_vram_per_layer_mb: float = 75.0,
        max_layers: int = 36,
    ) -> None:
        self.safety_margin_mb = safety_margin_mb
        self.default_vram_per_layer_mb = default_vram_per_layer_mb
        self.max_layers = max_layers

    def recommend(
        self,
        free_vram_mb: float,
        results_csv: Optional[str | Path] = None,
        model_path: Optional[str | Path] = None,
        kv_cache_mb: float = 0.0,
        context_size: int = 2048,
        free_ram_mb: Optional[float] = None,
        total_ram_mb: Optional[float] = None,
    ) -> ScheduleDecision:
        """Recommend GPU layers and KV policy from VRAM, RAM, model size, and history."""
        per_layer_mb = self.default_vram_per_layer_mb
        max_layers = self.max_layers
        size_mb = 0.0

        if model_path is not None and Path(model_path).exists():
            size_mb = Path(model_path).stat().st_size / (1024 * 1024)
            if size_mb > 0:
                per_layer_mb, max_layers = estimate_vram_per_layer_mb(size_mb)

        kv_type, flash_attn = choose_kv_policy(
            context_size=context_size,
            free_vram_mb=free_vram_mb,
            model_size_mb=size_mb,
        )

        ram_warning = False
        ram_note = ""
        if free_ram_mb is not None and total_ram_mb and total_ram_mb > 0:
            used_ratio = 1.0 - (free_ram_mb / total_ram_mb)
            if used_ratio >= 0.80:
                ram_warning = True
                ram_note = f" [RAM pressure: {used_ratio * 100:.0f}% used]"

        usable = max(0.0, free_vram_mb - self.safety_margin_mb - kv_cache_mb)
        heuristic_layers = choose_gpu_layers(
            free_vram_mb=free_vram_mb - kv_cache_mb,
            estimated_vram_per_layer_mb=per_layer_mb,
            safety_margin_mb=self.safety_margin_mb,
            max_layers=max_layers,
        )

        # If empirical sweep data exists, pick the fastest stable config that fits.
        if results_csv is not None and Path(results_csv).exists():
            best = self._best_empirical_layers(Path(results_csv), free_vram_mb)
            if best is not None:
                strategy = classify_strategy(best, max_layers)
                return ScheduleDecision(
                    gpu_layers=best,
                    strategy=strategy,
                    usable_vram_mb=round(usable, 2),
                    estimated_vram_per_layer_mb=per_layer_mb,
                    kv_type=kv_type,
                    flash_attn=flash_attn,
                    ram_pressure_warning=ram_warning,
                    reason=(
                        f"Selected {best} GPU layers from empirical results "
                        f"(highest generation tok/s within {free_vram_mb:.0f} MiB free VRAM; "
                        f"kv={kv_type}, fa={flash_attn}).{ram_note}"
                    ),
                )

        strategy = classify_strategy(heuristic_layers, max_layers)
        recommended_layers = 99 if heuristic_layers >= max_layers else heuristic_layers
        return ScheduleDecision(
            gpu_layers=recommended_layers,
            strategy=strategy,
            usable_vram_mb=round(usable, 2),
            estimated_vram_per_layer_mb=per_layer_mb,
            kv_type=kv_type,
            flash_attn=flash_attn,
            ram_pressure_warning=ram_warning,
            reason=(
                f"Model-aware estimate: {usable:.0f} MiB usable VRAM / "
                f"{per_layer_mb:.1f} MiB per layer (max {max_layers} layers; "
                f"kv={kv_type}, fa={flash_attn}).{ram_note}"
            ),
        )

    def _best_empirical_layers(
        self, csv_path: Path, free_vram_mb: float
    ) -> Optional[int]:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            return None

        required = {"gpu_layers", "gen_tok_s", "peak_vram_mb", "status"}
        if not required.issubset(df.columns):
            return None

        ok = df[df["status"] == "ok"].copy()
        if ok.empty:
            return None

        budget = max(0.0, free_vram_mb - (self.safety_margin_mb * 0.5))
        fits = ok[ok["peak_vram_mb"] <= budget]
        candidates = fits if not fits.empty else ok

        grouped = (
            candidates.groupby("gpu_layers", as_index=False)["gen_tok_s"]
            .median()
            .sort_values("gen_tok_s", ascending=False)
        )
        if grouped.empty:
            return None
        return int(grouped.iloc[0]["gpu_layers"])
