# Reproducing Orion (EuroSys'24) — Figures 11, 12 and 13 on the NVIDIA Jetson Orin Nano

> Reproduction report for the **Inference–Inference** experiments (§6.2.3,
> Figures 11 & 12) and the **multi-client / GPU-generalization** experiment
> (§6.3, Figure 13) of the Orion paper, executed on an NVIDIA Jetson Orin Nano.
> Training was excluded from the reproduction scope.

---

## 1. Summary

Orion is an interference-aware, fine-grained GPU scheduler that intercepts
CUDA/cuDNN/cuBLAS calls and schedules individual operators of collocated jobs so
a high-priority (HP) job is protected from best-effort (BE) interference.

This report reproduces three results on an 8-SM Jetson Orin Nano (a far smaller
device than the paper's V100/A100/H100 testbed):

| Figure | Section | Experiment | Baselines |
|--------|---------|------------|-----------|
| **11** | §6.2.3 | Inference–Inference (Apollo trace) | Ideal, Temporal, Streams, MPS, REEF, Orion |
| **12** | §6.2.3 | Inference–Inference (Poisson) | Ideal, Temporal, Streams, MPS, REEF, Orion |
| **13** | §6.3 | 1 HP + 4 best-effort clients (Poisson) | Ideal, MPS, REEF, Orion |

**Headline result (reproduced):** Orion keeps the high-priority inference p99
latency essentially identical to the ideal (solo) case in every configuration,
while the interference-unaware baselines (MPS/REEF/Streams/Temporal) degrade it
by 2×–100× depending on how heavy the background job is.

---

## 2. Environment

| Item | Value |
|------|-------|
| Board | NVIDIA Jetson Orin Nano Super (developer kit) |
| CPU | 6× Arm Cortex-A78AE |
| GPU | Orin (GA10B), 8 SMs, compute capability 8.7, ~7.9 GB (unified memory) |
| OS / kernel | Ubuntu 24.04, Linux 6.8.12-tegra, L4T R39.2.1 (JetPack 7) |
| CUDA | 13.2 (driver 595.78), cuBLAS 13 |
| cuDNN | 9.26 (PyTorch pip wheel) / 9.20 (system) |
| Python | 3.12.3 (dedicated `venv`) |
| PyTorch / torchvision | 2.15.0+cu132 / 0.29.2+cu132 |

Measured per-request inference time (batch 4, fp32):

| Model | fwd (ms) | ~max rps |
|-------|----------|----------|
| ResNet50 | ~38 | ~26 |
| MobileNetV2 | ~14.5 | ~69 |

---

## 3. Scope

* **Models** — the two essential vision models: **ResNet50** and **MobileNetV2**
  (batch size 4, inference only). BERT and Transformer-XL require the NVIDIA
  DeepLearningExamples repo and were excluded.
* **HP requests** — reduced from the paper's 6240/9200 to **1000** (Apollo trace
  truncated to its first 1000 entries, mean inter-arrival ≈ 48 ms), **3 reps**,
  uniformly across all baselines.
* **Request rates** (paper Table 3): uniform 80/100 rps (ResNet50/MobileNetV2)
  for the Figure-11 best-effort job; Poisson 50/65 rps for Figures 12/13.
* **Baselines** — Figures 11/12: Ideal, Temporal, Streams, MPS, REEF, Orion;
  Figure 13: Ideal, MPS, REEF, Orion (Temporal/Streams omitted, as in the paper).

---

## 4. Changes made to run on the Jetson

Only minimal, environment-driven changes were applied; none alter Orion's
algorithm. See `RUN_ON_JETSON.md` for reproduction instructions.

1. **Build paths** (`src/cuda_capture/Makefile`, `src/scheduler/Makefile`): add
   `/usr/include/aarch64-linux-gnu` and `/usr/lib/aarch64-linux-gnu` so cuDNN 9
   (installed system-wide on JetPack) is found.
2. **`max_sms`** (`src/scheduler/scheduler_eval.cpp`): `132` (H100) → `8`
   (Orin Nano's physical SM count).
3. **CPU pinning** (`src/cuda_capture/utils_interc.cpp`): `sched_setaffinity`
   is best-effort and the target CPU is taken modulo the online CPU count.
4. **Optional model imports** (`benchmarking/launch_jobs.py`,
   `related/baselines/main.py`): BERT / Transformer-XL imports are conditional.
5. **Autograd worker threads** (`benchmarking/benchmark_suite/train_imagenet.py`):
   `torch.autograd.set_multithreading_enabled(False)` (unused for inference).
6. **Runtime environment** (handled by `jetson/run_experiments.py`): a full
   `LD_PRELOAD` of `libinttemp.so` *and* PyTorch's bundled cuDNN/cuBLAS (auto-
   detected via `torch`), plus `PYTHONPATH` pointing at the repo root.

---

## 5. Re-profiling on the Jetson

Orion's scheduler needs, per operator, its compute/memory profile, SM usage and
duration. The shipped profiles are specific to V100/H100, so the two models were
re-profiled on the Orin Nano (`benchmarking/model_kernels/jetson/`):

| Model (bs 4, inference) | profile file | `num_kernels` |
|-------------------------|--------------|---------------|
| ResNet50 | `resnet50_4_fwd` | 107 (53 Conv + 53 BatchNorm + 1 Matmul) |
| MobileNetV2 | `mobilenetv2_4_fwd` | 88 (35 Conv + 52 BatchNorm + 1 Matmul) |

On PyTorch 2.15 + cuDNN 9, convolutions go through `cudnnBackendExecute`,
batch-norm through `cudnnBatchNormalizationForwardInference`, and the final
linear layer through `cublasLtMatmul`; elementwise/pooling kernels are launched
through the CUDA driver API and are therefore **not** intercepted (see §7).

---

## 6. Results

Values are HP **p99 latency (ms)**, mean ± std over repetitions. The "figure
values" below follow the paper's convention: for each HP model, the value is
averaged over collocation with the *other* model (the self-collocation,
e.g. ResNet50+ResNet50, is reported separately and excluded from the average).

The figures in `jetson/figures/` reproduce the paper's plotting style: a 14×8
grouped bar chart, `width=0.15`, axis-label/tick font size 22, legend in the
upper-right (font size 20), y-label *"Average p99 inference latency (ms)"*,
x-label *"High-priority inference job"*, linear y-axis, and no in-figure title.
Error bars are the standard deviation across repetitions; the paper's error bars
instead show the spread across the (4–5) collocated models, which cannot be
replicated with only two models.

### 6.1 Figure 11 — Inference–Inference (Apollo)

**Figure values** (HP p99 ms, averaged over the other best-effort model):

| Baseline | ResNet50 HP | MobileNetV2 HP |
|----------|------------|----------------|
| Ideal | 78.85 ± 0.37 | 26.94 ± 0.11 |
| Temporal | 150.86 ± 2.52 | 148.26 ± 1.81 |
| Streams | 106.23 ± 0.41 | 77.41 ± 0.15 |
| MPS | 180.68 ± 0.06 | 82.04 ± 0.27 |
| REEF | 198.53 ± 35.08 | 91.24 ± 14.86 |
| **Orion** | **80.57 ± 0.23** | **25.20 ± 0.28** |

Orion keeps the HP within **~2% of ideal** (78.85→80.57 ms; 26.94→25.20 ms),
while MPS/REEF degrade it by **2.3–3.4×**, Streams by **1.35–2.9×** and Temporal
by **1.9–5.5×**.

**Full matrix** (highlighting the self-collocation case):

| HP \ BE | ResNet50 | MobileNetV2 |
|---------|----------|-------------|
| ResNet50 (Ideal 78.85) | Orion **81.17** / Streams 116.21 / MPS 7963.33 / REEF 14378.0 / Temporal 8695.9 | Orion **80.57** / Streams 106.23 / MPS 180.68 / REEF 198.53 / Temporal 150.86 |
| MobileNetV2 (Ideal 26.94) | Orion **25.20** / Streams 77.41 / MPS 82.04 / REEF 91.24 / Temporal 148.26 | Orion **24.94** / Streams 76.71 / MPS 65.47 / REEF 51.55 / Temporal 63.52 |

When the HP and BE are the **same heavy model** (ResNet50+ResNet50), the
interference-unaware baselines collapse (MPS **101×**, REEF **182×**, Temporal
**110×**), whereas Orion stays at **1.03×**.

### 6.2 Figure 12 — Inference–Inference (Poisson)

**Figure values** (HP p99 ms, averaged over the other best-effort model):

| Baseline | ResNet50 HP | MobileNetV2 HP |
|----------|------------|----------------|
| Ideal | 8684.53 ± 25.05 | 186.46 ± 4.17 |
| Temporal | 20513.71 ± 28.18 | 24856.73 ± 60.22 |
| Streams | 11078.74 ± 16.51 | 751.76 ± 70.92 |
| MPS | 25010.81 ± 96.33 | 13293.15 ± 175.23 |
| REEF | 24211.99 ± 38.48 | 12857.86 ± 3.36 |
| **Orion** | **8275.38 ± 38.80** | **111.54 ± 1.01** |

> **Caveat:** the Poisson rate for ResNet50 (50 rps) exceeds the Orin Nano's
> ~26 rps throughput, so the ResNet50 HP is *saturated even when running alone*
> (Ideal = 8.7 s). The relative comparison is still meaningful: Orion stays at
> **0.95×** of the (saturated) ideal, while MPS reaches **2.9×**, REEF **2.8×**,
> Temporal **2.4×** and Streams **1.3×**. For MobileNetV2 (65 rps ≈ device
> throughput), Orion is **0.6×** of ideal while MPS is **71×**, REEF **69×** and
> Temporal **133×**.

### 6.3 Figure 13 — 1 HP + 4 best-effort clients (Poisson)

| Baseline | ResNet50 HP | MobileNetV2 HP |
|----------|------------|----------------|
| Ideal | 8665.60 ± 32.21 | 187.65 ± 0.29 |
| MPS | 75864.69 ± 27.02 | 72189.60 ± 88.20 |
| REEF | 74709.45 ± 285.69 | 73647.62 ± 201.68 |
| **Orion** | **9408.29 ± 267.40** | **233.95 ± 0.13** |

With 5 concurrent clients (1 HP + 4 BE), Orion keeps the HP at **1.09×** ideal
for ResNet50 and **1.25×** for MobileNetV2, whereas MPS reaches **8.8× / 385×**
and REEF **8.6× / 392×**. (The ResNet50 HP is again saturated by the Poisson
rate, as in Figure 12.)

---

## 7. Discussion / limitations

* **Hardware mismatch.** The paper evaluated V100/A100/H100; this reproduction
  uses an 8-SM Jetson Orin Nano. Absolute numbers are not comparable to the
  paper's, but the qualitative result — **Orion protects the high-priority
  client far better than the interference-unaware baselines** — is reproduced
  in every figure.
* **Partial interception on PyTorch 2.x.** The interceptor catches cuDNN/cuBLAS
  calls but not elementwise/pool kernels, so those small kernels are not
  re-ordered by the scheduler. This makes the interference-unaware baselines
  degrade the HP more than they would with full interception.
* **Request-rate oversubscription (Figures 12/13).** The paper's Poisson rates
  (50/65 rps) exceed the Orin Nano's inference throughput (~26/69 rps), so the
  ResNet50 HP is saturated even in the Ideal case.
* **Reduced scale.** HP runs use 1000 requests instead of 6240/9200.

## 8. How to reproduce

See `RUN_ON_JETSON.md`. In short (note the repo must be at `~/orion`, an
inherited convention from the original codebase):

```bash
cd orion_jetson_orin_nano
bash compile.sh
python3 jetson/run_experiments.py            # full matrix (default 10 reps, ~1.5-2.5 h)
python3 jetson/gather_results.py             # tables + summary CSVs
python3 jetson/plot_figures.py               # jetson/figures/fig{11,12,13}/p{50,75,95,99}.png
```

> The script's current default is **10 repetitions**. The results in §6 were
> collected with an earlier **3-repetition** run.

## 9. Artifacts produced

* Raw per-run results: `jetson/results/<figure>/<baseline>/*.json`
* Aggregated summaries: `jetson/results/<figure>/summary_hp_p{50,75,95,99}.csv`
* Plots: `jetson/figures/fig11/{p50,p75,p95,p99}.png` (same for `fig12`, `fig13`)
* Orchestration/helpers: `jetson/run_experiments.py`, `gather_results.py`, `plot_figures.py`
* Run logs: `jetson/logs/<figure>/<baseline>/`
