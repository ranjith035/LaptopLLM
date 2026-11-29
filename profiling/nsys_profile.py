"""Phase 3: NVIDIA Nsight Systems (nsys) profiler wrapper for llama-bench.exe."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
from typing import List, Optional

from scheduler.memory_manager import load_hardware_config

DEFAULT_NSYS_PATHS = [
    r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64\nsys.exe",
    r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.0\host\target-windows-x64\nsys.exe",
]


def find_nsys_exe(configured_path: Optional[str] = None) -> Path:
    """Locate nsys.exe from config, PATH, or standard NVIDIA install directories."""
    if configured_path and Path(configured_path).exists():
        return Path(configured_path)
    which_hit = shutil.which("nsys")
    if which_hit:
        return Path(which_hit)
    for candidate in DEFAULT_NSYS_PATHS:
        p = Path(candidate)
        if p.exists():
            return p
    raise FileNotFoundError("nsys.exe not found. Install NVIDIA Nsight Systems or set paths.nsys_exe.")


def build_nsys_command(
    nsys_exe: Path,
    bench_exe: Path,
    model_path: Path,
    report_prefix: Path,
    gpu_layers: int,
    prompt_tokens: int = 512,
    gen_tokens: int = 64,
) -> List[str]:
    """Construct `nsys profile` command capturing CUDA kernels, NVTX, and OS runtime."""
    return [
        str(nsys_exe),
        "profile",
        "--trace=cuda,nvtx,wddm",
        "--force-overwrite=true",
        "-o",
        str(report_prefix),
        str(bench_exe),
        "-m",
        str(model_path),
        "-p",
        str(prompt_tokens),
        "-n",
        str(gen_tokens),
        "-ngl",
        str(gpu_layers),
        "-r",
        "1",
    ]


def run_nsys_profile(
    nsys_exe: Path,
    bench_exe: Path,
    model_path: Path,
    out_dir: Path,
    gpu_layers: int,
    prompt_tokens: int = 512,
    gen_tokens: int = 64,
) -> Path:
    """Profile llama-bench with Nsight Systems and export summary stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"llama_ngl_{gpu_layers}"
    cmd = build_nsys_command(
        nsys_exe=nsys_exe,
        bench_exe=bench_exe,
        model_path=model_path,
        report_prefix=prefix,
        gpu_layers=gpu_layers,
        prompt_tokens=prompt_tokens,
        gen_tokens=gen_tokens,
    )
    print(f"Running Nsight Systems profile (ngl={gpu_layers})...")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"nsys profile failed:\n{proc.stderr}\n{proc.stdout}")

    rep_file = Path(f"{prefix}.nsys-rep")
    stats_cmd = [
        str(nsys_exe),
        "stats",
        "--report",
        "cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum",
        str(rep_file),
    ]
    stats_proc = subprocess.run(stats_cmd, capture_output=True, text=True, check=False)
    stats_txt = out_dir / f"llama_ngl_{gpu_layers}_stats.txt"
    stats_txt.write_text(stats_proc.stdout + "\n" + stats_proc.stderr, encoding="utf-8")
    print(f"Saved report: {rep_file}")
    print(f"Saved stats:  {stats_txt}")
    return rep_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile llama-bench with Nsight Systems.")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--model", choices=["3b", "7b"], default="7b")
    parser.add_argument("--layers", type=int, nargs="+", default=[22, 24, 99])
    parser.add_argument("--out-dir", default="profiling/reports")
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    paths = cfg["paths"]
    nsys_exe = find_nsys_exe(paths.get("nsys_exe"))
    bench_exe = Path(paths["llama_bench_exe"])
    model_path = Path(paths["model_7b_path"] if args.model == "7b" else paths["model_path"])
    out_dir = Path(args.out_dir)

    for ngl in args.layers:
        run_nsys_profile(
            nsys_exe=nsys_exe,
            bench_exe=bench_exe,
            model_path=model_path,
            out_dir=out_dir,
            gpu_layers=ngl,
        )


if __name__ == "__main__":
    main()
