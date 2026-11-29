# Phase 3: C++ / CUDA Profiling & Async Prefetch Guide

## 1. Profile `llama.cpp` with Nsight Systems (`nsys`)
Nsight Systems is located at:
`C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64\nsys.exe`

Run the automated profiler for `ngl=22`, `24`, and `99` on Qwen 2.5 7B:

```powershell
python -m profiling.nsys_profile --model 7b --layers 22 24 99
```

This generates `.nsys-rep` timelines (openable in the **Nsight Systems GUI**) and text summaries in `profiling/reports/llama_ngl_*_stats.txt`.

## 2. What to Inspect in the `nsys stats` Output
1. **`cuda_gpu_mem_time_sum`:** Compare total `HtoD` (Host-to-Device) and `DtoH` (Device-to-Host) copy time at `ngl=22` vs `ngl=24` vs `ngl=99`.
   * At `ngl=99`, Windows Shared GPU memory paging causes heavy PCIe stalls and driver page migrations.
2. **`cuda_gpu_kern_sum`:** Check whether `ggml_cuda` matmul kernels (`mul_mat_q`) are idle waiting for CPU layers (`layers 22..27`) during decode.

## 3. Where C++ Runtime Modifications Go (When Justified)
* **Async weight / activation overlap:** In `C:\LaptopLLM\llama.cpp\ggml\src\ggml-cuda\`, use a secondary `cudaStream_t` with `cudaMemcpyAsync` for CPU-offloaded layer outputs (`DtoH` / `HtoD`) overlapped with compute on the primary stream.
* **Three-tier memory (`VRAM ↔ 16 GB RAM ↔ NVMe SSD`):** Run `python -m experiments.experiment_005_three_tier` to measure `mmap_on` vs `mmap_off_ram_preload` before modifying `llama-mmap.cpp`.
