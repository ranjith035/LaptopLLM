"""Benchmark execution, llama-bench output parsing, and telemetry correlation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
import time
from typing import Optional

from engine.llama_runner import LlamaRunner
from monitoring.gpu_monitor import GPUMonitor, TelemetrySampler
from monitoring.metrics import TelemetrySummary, summarize_snapshots


@dataclass
class BenchmarkRecord:
    """Single Experiment 001 benchmark record combining throughput and telemetry."""

    timestamp: float
    gpu_layers: int
    prompt_tokens: int
    gen_tokens: int
    repetitions: int
    prompt_tok_s: float
    gen_tok_s: float
    peak_vram_mb: float
    mean_vram_mb: float
    peak_ram_mb: float
    mean_gpu_util_pct: float
    mean_cpu_util_pct: float
    peak_gpu_temp_c: float
    status: str
    error_detail: str = ""

    def to_dict(self) -> dict:
        """Convert record to dictionary for CSV export."""
        return asdict(self)


def parse_llama_bench_json(stdout: str) -> tuple[float, float]:
    """Parse prompt (pp) and generation (tg) tokens/sec from `llama-bench -o json`."""
    data = json.loads(stdout)
    prompt_tok_s = 0.0
    gen_tok_s = 0.0
    for entry in data:
        n_prompt = int(entry.get("n_prompt", 0))
        n_gen = int(entry.get("n_gen", 0))
        avg_ts = float(entry.get("avg_ts", 0.0))
        if n_prompt > 0 and n_gen == 0:
            prompt_tok_s = avg_ts
        elif n_gen > 0 and n_prompt == 0:
            gen_tok_s = avg_ts
    return round(prompt_tok_s, 2), round(gen_tok_s, 2)


_TABLE_ROW_RE = re.compile(
    r"\|\s*[^|]+\|\s*[^|]+\|\s*[^|]+\|\s*[^|]+\|\s*[^|]+\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*±",
    re.IGNORECASE,
)


def parse_llama_bench_table(stdout: str) -> tuple[float, float]:
    """Fallback parser for default markdown table output from llama-bench."""
    prompt_tok_s = 0.0
    gen_tok_s = 0.0
    for match in _TABLE_ROW_RE.finditer(stdout):
        test_name = match.group(1).lower()
        tok_s = float(match.group(2))
        if test_name.startswith("pp"):
            prompt_tok_s = tok_s
        elif test_name.startswith("tg"):
            gen_tok_s = tok_s
    return round(prompt_tok_s, 2), round(gen_tok_s, 2)


def parse_llama_bench_output(stdout: str) -> tuple[float, float]:
    """Parse prompt and generation throughput from JSON or markdown table output."""
    stripped = stdout.strip()
    if stripped.startswith("["):
        return parse_llama_bench_json(stripped)
    return parse_llama_bench_table(stdout)


def run_single_benchmark(
    runner: LlamaRunner,
    monitor: GPUMonitor,
    model_path: str,
    gpu_layers: int,
    prompt_tokens: int = 512,
    gen_tokens: int = 128,
    repetitions: int = 3,
    sample_interval_sec: float = 0.5,
    cache_type_k: Optional[str] = None,
    cache_type_v: Optional[str] = None,
    flash_attn: Optional[bool] = None,
    load_mode: Optional[str] = None,
) -> BenchmarkRecord:
    """Run llama-bench for one GPU layer setting while recording hardware telemetry."""
    sampler = TelemetrySampler(monitor=monitor, interval_sec=sample_interval_sec)
    sampler.start()
    try:
        result = runner.run_bench(
            model_path=model_path,
            gpu_layers=gpu_layers,
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            repetitions=repetitions,
            output_format="json",
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            flash_attn=flash_attn,
            load_mode=load_mode,
        )
    finally:
        snapshots = sampler.stop()

    summary: TelemetrySummary = summarize_snapshots(snapshots)
    prompt_tok_s = 0.0
    gen_tok_s = 0.0
    status = "ok"
    error_detail = ""

    if result.oom_detected:
        status = "oom"
        error_detail = result.stderr.strip() or "OOM detected"
    elif result.returncode != 0:
        status = "error"
        error_detail = result.stderr.strip() or f"Exit code {result.returncode}"
    else:
        try:
            prompt_tok_s, gen_tok_s = parse_llama_bench_output(result.stdout)
        except Exception as exc:
            status = "parse_error"
            error_detail = str(exc)

    return BenchmarkRecord(
        timestamp=time.time(),
        gpu_layers=gpu_layers,
        prompt_tokens=prompt_tokens,
        gen_tokens=gen_tokens,
        repetitions=repetitions,
        prompt_tok_s=prompt_tok_s,
        gen_tok_s=gen_tok_s,
        peak_vram_mb=summary.peak_vram_mb,
        mean_vram_mb=summary.mean_vram_mb,
        peak_ram_mb=summary.peak_ram_mb,
        mean_gpu_util_pct=summary.mean_gpu_util_pct,
        mean_cpu_util_pct=summary.mean_cpu_util_pct,
        peak_gpu_temp_c=summary.peak_gpu_temp_c,
        status=status,
        error_detail=error_detail,
    )
