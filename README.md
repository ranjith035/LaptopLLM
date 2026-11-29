# LaptopLLM

Adaptive LLM inference controller, telemetry engine, and benchmark suite built around `llama.cpp` for constrained hardware (**Windows 11 · GTX 1650 Max-Q 4GB VRAM · 16GB RAM**).

## Architecture (Phase 1)

LaptopLLM acts as an external Python controller and telemetry layer around an unmodified, commit-pinned `llama.cpp` CUDA build (`CMAKE_CUDA_ARCHITECTURES=75`).

```text
Application / Dashboard (Streamlit + CLI)
        │
Adaptive Inference Controller (scheduler, memory manager, predictor)
        │
llama.cpp CUDA Runtime (llama-bench.exe / llama-cli.exe)
```

## Setup Prerequisites (Windows 11)

1. **Visual Studio 2022 Community** with *Desktop development with C++*
2. **CUDA Toolkit 12.8** (`nvcc --version`)
3. **CMake** & **Git**
4. **Python 3.11**

### Build `llama.cpp` for GTX 1650 (Turing, SM 75)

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

### Download Initial Model

Download **Qwen 2.5 3B Instruct (`Q4_K_M`)** GGUF and save it to:

```text
C:\LaptopLLM\models\qwen2.5-3b-q4.gguf
```

### Install Python Dependencies

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running Experiment 001 (GPU Offload Sweep)

PowerShell-only sweep (raw `llama-bench` logs):

```powershell
.\experiments\offload_sweep.ps1
```

Full Python sweep with NVML + RAM telemetry saved to `experiments/results.csv`:

```powershell
python -m experiments.offload_sweep
```

## Launching the Telemetry & Benchmark Dashboard

```powershell
streamlit run dashboard/app.py
```

## Running Unit Tests

```powershell
pytest -q
```
