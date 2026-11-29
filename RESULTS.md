# LaptopLLM Experimental Results

**Hardware:** Windows 11 · 16 GB System RAM · NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM, Turing SM 75, Driver `610.62`)  
**Runtime:** `llama.cpp` compiled natively with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`

---

## 1. Experiment 001 — Qwen 2.5 3B (`Q4_K_M`, `p=512, n=128, r=3`)

| GPU Layers (`-ngl`) | Prompt (`pp`, tok/s) | Generation (`tg`, tok/s) | Peak VRAM (MiB) | Peak Temp (°C) |
| --- | --- | --- | --- | --- |
| 0 (CPU only) | 180.18 | 16.88 | 824.44 | 70.0 |
| 8 | 184.27 | 16.92 | 1146.44 | 69.0 |
| 16 | 190.17 | 21.84 | 1488.44 | 69.0 |
| 24 | 194.06 | 33.14 | 1822.44 | 73.0 |
| **99 (Full offload)** | **201.87** | **51.79** | **2394.44** | **74.0** |

**Takeaway:** 3B fits cleanly inside 4 GB dedicated VRAM (~43.6 MiB/layer incremental). Full offload achieves **3.07×** faster decode than CPU-only.

---

## 2. Experiment 002 — Qwen 2.5 7B (`Q4_K_M`, `p=512, n=128, r=3`)

| GPU Layers (`-ngl`) | Prompt (`pp`, tok/s) | Generation (`tg`, tok/s) | Peak VRAM (MiB) | Peak Temp (°C) |
| --- | --- | --- | --- | --- |
| 0 (CPU only) | 83.30 | 9.53 | 1010.44 | 62.0 |
| 8 | 87.08 | 9.03 | 1972.44 | 67.0 |
| 12 | 86.71 | 9.51 | 2508.44 | 69.0 |
| 16 | 89.44 | 14.10 | 3024.44 | 70.0 |
| 20 | 90.48 | 17.86 | 3540.44 | 73.0 |
| **24 (Optimal Hybrid)** | **91.68** | **20.97** | **4076.44** | **74.0** |
| 99 (Spills to Shared RAM) | 77.16 | 11.43 | 4064.44 | 74.0 |

**Takeaway:** Naive max offload (`-ngl 99`) exceeds 4 GB dedicated VRAM and spills into Windows Shared GPU memory over PCIe, cutting decode speed nearly in half (`20.97` → `11.43 tok/s`).

---

## 3. Head-to-Head: LaptopLLM Adaptive vs. Static `-ngl 99`

| Model | Mode | Selected `-ngl` | Prompt (`pp`, tok/s) | Decode (`tg`, tok/s) | Peak VRAM (MiB) | Decode Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 3B Q4 | Static `llama.cpp` | 99 | 201.84 | 48.44 | 2394.44 | — |
| Qwen 2.5 3B Q4 | **LaptopLLM Adaptive** | **99** | **201.82** | **52.25** | **2394.44** | **+7.9%** |
| Qwen 2.5 7B Q4 | Static `llama.cpp` | 99 | 73.94 | 9.89 | 4064.44 | — |
| Qwen 2.5 7B Q4 | **LaptopLLM Adaptive** | **22** | **91.27** | **19.06** | **3810.44** | **+92.7%** |

---

## 4. Experiment 003 — KV-Cache Quantization (`Qwen 2.5 7B Q4_K_M`, `p=2048, n=128, r=2, fa=1`)

| KV Type | GPU Layers | Prompt (`pp`, tok/s) | Decode (`tg`, tok/s) | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- |
| `f16` | 22 | 86.32 | 18.93 | 3864.44 |
| `f16` | **24** | **87.19** | **21.00** | **4074.44** |
| `f16` | 26 | 73.30 | 22.55 | 4072.44 |
| `q8_0` | 22 | 86.25 | 18.59 | 3830.44 |
| `q8_0` | 24 | 85.27 | 20.18 | 4076.44 |
| `q8_0` | 26 | 79.09 | 22.16 | 4076.44 |
| `q4_0` | 22 | 86.29 | 18.58 | 3808.44 |
| `q4_0` | 24 | 86.96 | 20.43 | 4074.44 |
| `q4_0` | 26 | 78.95 | 22.06 | 4068.44 |

**Takeaway:** Because Qwen 2.5 7B uses Grouped Query Attention (GQA), KV quantization saves ~34–56 MiB at `p=2048` (`ngl=22`) and recovers **+7.9%** prefill speed at the `ngl=26` boundary (`73.30` → `79.09 tok/s`).

---

## 5. Experiment 004 — Live VRAM Contention (`Qwen 2.5 7B Q4_K_M`)

| Simulated Contention | Effective Free VRAM | Adaptive Choice | Prompt (`pp`, tok/s) | Decode (`tg`, tok/s) | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- |
| 0 MiB | 3938 MiB | `ngl=22`, `q8_0`, `fa=True` | 84.28 | 15.75 | 3816.92 |
| 1000 MiB | 2938 MiB | `ngl=15`, `q8_0`, `fa=True` | 87.65 | 12.42 | 2910.92 |
| 1800 MiB | 2138 MiB | `ngl=10`, `q8_0`, `fa=True` | 87.49 | 9.59 | 2256.92 |

**Takeaway:** Even with **1,000 MiB** of VRAM reserved for other apps, LaptopLLM (`12.42 tok/s`) stays under budget and outperforms static `-ngl 99` (`9.89 tok/s`).

---

## 6. Phase 3 — NVIDIA Nsight Systems (`nsys`) Profiling (`Qwen 2.5 7B Q4_K_M`)

| Metric (`nsys stats`) | `ngl=22` | `ngl=24` | `ngl=99` | Slowdown (`22` → `99`) |
| --- | --- | --- | --- | --- |
| `cudaStreamSynchronize` total | 8.77 s (79.1%) | 8.98 s (80.6%) | **13.26 s (85.4%)** | +51% (`27.5 ms` avg vs `9.2 ms`) |
| `mul_mat_vec_q` (decode) | 17.43 ms | 19.04 ms | **63.60 ms** | 3.6× slower |
| `k_bin_bcast<op_add>` | 11.96 ms | 11.92 ms | **135.22 ms** | 11.3× slower |
| `rope_neox` | 4.39 ms | 4.31 ms | **47.11 ms** | 10.7× slower |
| `rms_norm_f32` | 4.47 ms | 4.90 ms | **87.18 ms** | 19.5× slower |

**Takeaway:** Every memory-bandwidth-bound kernel slows down **3.6×–19.5×** at `ngl=99` because WDDM pages tensors over PCIe from Shared GPU memory instead of dedicated GDDR VRAM.

---

## 7. Experiment 005 — Three-Tier Load Mode (`Qwen 2.5 7B Q4_K_M`, `ngl=23`)

| Load Mode (`-lm`) | Prompt (`pp`, tok/s) | Decode (`tg`, tok/s) | Peak RAM (MiB) | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- |
| `mmap` | 91.00 | 20.52 | 12457.73 | 3940.92 |
| `none` | 91.47 | 20.31 | **9273.16** | 3940.92 |

**Takeaway:** `-lm none` achieves the same throughput as `mmap` while using **~3.18 GB less peak system RAM**.

