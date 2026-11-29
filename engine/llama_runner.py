"""Subprocess wrapper for launching llama-bench.exe and llama-cli.exe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import List, Optional


@dataclass
class RunResult:
    """Captured result from a llama.cpp subprocess invocation."""

    command: List[str]
    returncode: int
    stdout: str
    stderr: str
    oom_detected: bool

    @property
    def ok(self) -> bool:
        """Return True when the process exited cleanly without OOM."""
        return self.returncode == 0 and not self.oom_detected


OOM_MARKERS = (
    "out of memory",
    "cudamalloc failed",
    "cuda error: out of memory",
    "failed to allocate",
)


def detect_oom(output: str) -> bool:
    """Return True if stdout/stderr indicates a CUDA or system OOM failure."""
    lowered = output.lower()
    return any(marker in lowered for marker in OOM_MARKERS)


class LlamaRunner:
    """Executes compiled llama.cpp binaries with explicit hardware parameters."""

    def __init__(self, bench_exe: str | Path, cli_exe: Optional[str | Path] = None) -> None:
        self.bench_exe = Path(bench_exe)
        self.cli_exe = Path(cli_exe) if cli_exe else None

    def run_bench(
        self,
        model_path: str | Path,
        gpu_layers: int,
        prompt_tokens: int = 512,
        gen_tokens: int = 128,
        repetitions: int = 3,
        output_format: str = "json",
        timeout_sec: int = 600,
        cache_type_k: Optional[str] = None,
        cache_type_v: Optional[str] = None,
        flash_attn: Optional[bool] = None,
        load_mode: Optional[str] = None,
    ) -> RunResult:
        """Run llama-bench for a given GPU offload and KV-cache configuration."""
        if not self.bench_exe.exists():
            raise FileNotFoundError(f"llama-bench executable not found: {self.bench_exe}")
        model = Path(model_path)
        if not model.exists():
            raise FileNotFoundError(f"Model file not found: {model}")

        cmd = [
            str(self.bench_exe),
            "-m",
            str(model),
            "-p",
            str(prompt_tokens),
            "-n",
            str(gen_tokens),
            "-ngl",
            str(gpu_layers),
            "-r",
            str(repetitions),
            "-o",
            output_format,
        ]
        if cache_type_k:
            cmd.extend(["-ctk", cache_type_k])
        if cache_type_v:
            cmd.extend(["-ctv", cache_type_v])
        if flash_attn is not None:
            cmd.extend(["-fa", "1" if flash_attn else "0"])
        if load_mode:
            cmd.extend(["-lm", load_mode])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        return RunResult(
            command=cmd,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            oom_detected=detect_oom(combined),
        )

    def run_prompt(
        self,
        model_path: str | Path,
        prompt: str,
        gpu_layers: int,
        context_size: int = 2048,
        max_tokens: int = 128,
        timeout_sec: int = 300,
    ) -> RunResult:
        """Run a single prompt through llama-cli."""
        if self.cli_exe is None or not self.cli_exe.exists():
            raise FileNotFoundError(f"llama-cli executable not found: {self.cli_exe}")
        model = Path(model_path)
        if not model.exists():
            raise FileNotFoundError(f"Model file not found: {model}")

        cmd = [
            str(self.cli_exe),
            "-m",
            str(model),
            "-c",
            str(context_size),
            "-n",
            str(max_tokens),
            "-ngl",
            str(gpu_layers),
            "-p",
            prompt,
            "--no-display-prompt",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        return RunResult(
            command=cmd,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            oom_detected=detect_oom(combined),
        )
