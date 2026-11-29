# LaptopLLM

**Adaptive LLM Inference Controller & Telemetry Engine for 4 GB VRAM Laptops**

> *Can an intelligent, hardware-aware scheduler beat static `llama.cpp` configuration on a constrained 4 GB GPU laptop?*  
> **Yes — by +92.7% decode throughput on 7B models, proven with NVML telemetry and NVIDIA Nsight Systems (`nsys`) kernel profiling.**

---

## Why This Matters

Millions of laptops ship with **4 GB discrete GPUs** (e.g., GTX 1650 / 1650 Max-Q / RTX 2050 / RTX 3050 4GB) and **16 GB system RAM**. On Windows 11, running a 7B `Q4_K_M` model (~4.68 GB) with naive max offloading (`-ngl 99`) does **not** just fail cleanly—WDDM silently spills tensors into **Shared GPU memory** (system RAM over PCIe), cutting generation speed nearly in half.

**LaptopLLM** solves this by combining live NVML/RAM telemetry, GGUF-size-aware layer estimation, context-aware KV-cache quantization, and an adaptive `llama-server` launcher around a native CUDA (`SM 75`) `llama.cpp` build.

---

## Headline Experimental Outcomes

*Tested on Windows 11 · 16 GB RAM · NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM, Turing SM 75)*

| Benchmark | Static `llama.cpp` (`-ngl 99`) | **LaptopLLM Adaptive** | Improvement |
| --- | --- | --- | --- |
| **Qwen 2.5 7B (`Q4_K_M`) Decode** | `9.89 tok/s` (`4064 MiB`) | **`19.06 tok/s`** (`ngl=22`, `3810 MiB`) | **`+92.7%` faster** (**−254 MiB VRAM**) |
| **Qwen 2.5 7B (`Q4_K_M`) Prefill** | `73.94 tok/s` | **`91.27 tok/s`** | **`+23.4%` faster** |
| **Qwen 2.5 3B (`Q4_K_M`) Decode** | `48.44 tok/s` | **`52.25 tok/s`** (`ngl=99`, `2394 MiB`) | **Full offload parity** |
| **Under 1,000 MiB VRAM Contention (7B)** | `9.89 tok/s` (spills) | **`12.42 tok/s`** (`ngl=15`, `2911 MiB`) | **+25.6% faster, zero spillover** |
| **Three-Tier Load Mode (`-lm none` vs `mmap`)** | `12,458 MiB` peak RAM | **`9,273 MiB` peak RAM** (`20.31 tok/s`) | **−3.18 GB system RAM** |

### Root-Cause Proof via NVIDIA Nsight Systems (`nsys`)

Profiling `llama-bench.exe` with `nsys` (`--trace=cuda,nvtx,wddm`) proves *why* naive `-ngl 99` collapses on 4 GB VRAM:

* `cudaStreamSynchronize` stalls jump **+51%** (`8.77 s` at `ngl=22` → `13.26 s` at `ngl=99`).
* Memory-bandwidth-bound CUDA kernels slow down **3.6×–19.5×** due to WDDM Shared GPU memory paging over PCIe:
  * `mul_mat_vec_q` (decode): `17.43 ms` → `63.60 ms` (**3.6× slower**)
  * `k_bin_bcast<op_add>`: `11.96 ms` → `135.22 ms` (**11.3× slower**)
  * `rope_neox`: `4.39 ms` → `47.11 ms` (**10.7× slower**)
  * `rms_norm_f32`: `4.47 ms` → `87.18 ms` (**19.5× slower**)

Full tables and raw CSV datasets are documented in [RESULTS.md](RESULTS.md) and [experiments/](experiments/).

---

## Architecture

```text
+-------------------------------------------------------------------+
| Application Layer: OpenAI-Compatible Server · Streamlit Dashboard |
+-------------------------------------------------------------------+
                                 |
+-------------------------------------------------------------------+
| Adaptive Controller: GPUScheduler · MemoryManager · KV Policy     |
|  - Model-aware VRAM/layer estimation from GGUF size               |
|  - Automatic q8_0 KV cache + Flash Attention at >=4K context      |
|  - Live NVML VRAM + psutil RAM contention (>80% warning)          |
+-------------------------------------------------------------------+
                                 |
+-------------------------------------------------------------------+
| Native Runtime: llama.cpp (CUDA SM 75 · Hybrid CPU/GPU Execution) |
+-------------------------------------------------------------------+
```

---

## Quick Start (Windows 11 + CUDA)

### 1. Build `llama.cpp` for Turing (`SM 75`)

From the **x64 Native Tools Command Prompt for VS 2022**:

```powershell
mkdir C:\LaptopLLM
cd C:\LaptopLLM
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git rev-parse HEAD > ..\llama_cpp_commit.txt

cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --config Release -j 4
```

### 2. Install Python Environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

### 3. Launch the Adaptive Local Server & Chat UI

```powershell
python -m engine.server_manager --model 7b --context 4096 --port 8080
```

* **Browser Chat UI:** `http://127.0.0.1:8080`
* **OpenAI-Compatible API:** `http://127.0.0.1:8080/v1/chat/completions`

### 4. Run Experiments & Telemetry Dashboard

```powershell
python -m experiments.offload_sweep          # Experiment 001 (3B sweep)
python -m experiments.experiment_002_7b      # Experiment 002 (7B sweep)
python -m experiments.compare_adaptive       # Head-to-head: Adaptive vs Static -ngl 99
python -m experiments.experiment_003_kv      # Experiment 003 (f16 vs q8_0 vs q4_0 KV)
python -m experiments.experiment_004_contention  # Experiment 004 (VRAM contention)
python -m experiments.experiment_005_three_tier  # Experiment 005 (mmap vs none)
python -m profiling.nsys_profile --model 7b --layers 22 24 99  # Nsight Systems

streamlit run dashboard/app.py
```

---

## Project Structure

```text
LaptopLLM/
├── config/hardware.yaml          # Hardware limits, paths, and experiment configs
├── monitoring/                   # NVML GPU + psutil RAM telemetry & CSV logging
├── scheduler/                    # Model-aware GPUScheduler, KV policy, MemoryManager
├── engine/                       # LlamaRunner, Benchmark, InferenceController, ServerManager
├── experiments/                  # Reproducible benchmark scripts & CSV datasets
├── profiling/                    # Nsight Systems (nsys) wrapper & kernel stats reports
├── dashboard/app.py              # Streamlit live telemetry & experiment viewer
├── tests/                        # Unit tests for scheduler, parser, and Phase 2 policy
├── RESULTS.md                    # Full experimental tables & analysis
└── PHASES.md                     # 4-phase engineering roadmap
```
