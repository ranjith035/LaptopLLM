# LaptopLLM Development Phases

**Target Hardware:** Windows 11 · 16 GB System RAM · NVIDIA GeForce GTX 1650 with Max-Q Design (4 GB VRAM, Turing SM 75)

---

## Phase 1 — Telemetry, Benchmarks & Model-Aware Scheduler (Completed)
* Built `llama.cpp` natively on Windows 11 with CUDA (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`).
* Implemented NVML + `psutil` hardware monitoring (`monitoring/gpu_monitor.py`) with Windows Optimus error resilience.
* Implemented `LlamaRunner`, `TelemetrySampler`, `GPUScheduler`, and the Streamlit dashboard (`dashboard/app.py`).
* Completed **Experiments 001–003** and head-to-head comparison (`experiments/compare_adaptive.py`), achieving **+92.7% decode speedup** on Qwen 2.5 7B `Q4_K_M` (`19.06` vs `9.89 tok/s`) by avoiding Shared GPU memory spillover.
* Documented empirical findings in [RESULTS.md](RESULTS.md).

---

## Phase 2 — Production-Grade Adaptive Controller (Completed)
* **Live Contention Handling:** Implemented RAM pressure warnings (>80% used) and VRAM contention tracking; verified in Experiment 004 (`0 / 1000 / 1800 MiB` reserved).
* **Context-Aware KV Policy:** Implemented automatic `-ctk q8_0 -ctv q8_0 -fa on` switching when context ≥ 4096 or VRAM headroom is tight.
* **Local API / Server Mode:** Built `engine/server_manager.py` wrapping `llama-server.exe` with an OpenAI-compatible chat endpoint (`17.41 tok/s` live on 7B @ 4096 context).

---

## Phase 3 — Custom C++ / CUDA Profiling & Three-Tier Memory (Completed)
* **Nsight Systems Profiling:** Profiled `ngl=22`, `24`, and `99` via `profiling/nsys_profile.py`, proving `ngl=99` causes 3.6×–19.5× kernel slowdowns due to WDDM Shared GPU memory paging.
* **Three-Tier Memory Hierarchy (`VRAM ↔ 16 GB RAM ↔ NVMe SSD`):** Benchmarked `-lm mmap` vs `-lm none` in Experiment 005 (`none` saved ~3.18 GB peak RAM at identical speed).

---

## Phase 4 — Reproducible Release (Ready to Publish)
* Consolidated all experimental tables (Experiments 001–005 + `nsys`) into [RESULTS.md](RESULTS.md).
* Added `.gitignore` and initialized Git for publishing code, CSV datasets, and the Streamlit dashboard to **GitHub** and **Hugging Face**.
