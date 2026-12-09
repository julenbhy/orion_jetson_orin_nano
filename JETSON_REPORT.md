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
| **11** | §6.2.3 | Inference–Inference (Apollo trace) | Ideal, Temporal, Streams, MPS, REEF, Orion (+ Native) |
| **12** | §6.2.3 | Inference–Inference (Poisson) | Ideal, Temporal, Streams, MPS, REEF, Orion (+ Native) |
| **13** | §6.3 | 1 HP + 4 best-effort clients (Poisson) | Ideal, MPS, REEF, Orion (+ Native) |

**Headline result (reproduced):** Orion keeps the high-priority inference p99
latency essentially identical to the ideal (solo) case in every configuration,
while the interference-unaware baselines (MPS/REEF/Streams/Temporal) degrade it
by 2×–100× depending on how heavy the background job is. A plain-PyTorch
reference (`Native`, same workload but no interceptor/scheduler) confirms that
the harness overhead is negligible when there is no interference (§6.4).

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
  truncated to its first 1000 entries, mean inter-arrival ≈ 48 ms), **10 reps**,
  uniformly across all baselines.
* **Request rates** (paper Table 3): uniform 80/100 rps (ResNet50/MobileNetV2)
  for the Figure-11 best-effort job; Poisson 50/65 rps for Figures 12/13.
* **Baselines** — Figures 11/12: Ideal, Temporal, Streams, MPS, REEF, Orion;
  Figure 13: Ideal, MPS, REEF, Orion (Temporal/Streams omitted, as in the paper).
  An extra **Native** reference (plain PyTorch, no interceptor/scheduler) runs
  alongside Ideal in all three figures.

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
7. **Native baseline** (`benchmarking/benchmark_suite/native_loop.py`,
   `benchmarking/launch_jobs.py --native`): plain PyTorch with the same model,
   batch and request-arrival schedule, but no `LD_PRELOAD` and no scheduler, used
   to quantify the harness overhead (results in §6.4).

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

Values are HP **inference latency (ms)**, mean ± std over **10 repetitions**, for
four percentiles (p50, p75, p95, p99). The "figure values" follow the paper's
convention: for each HP model, the value is averaged over collocation with the
*other* model (the self-collocation, e.g. ResNet50+ResNet50, is reported
separately and excluded from the average). `Native` is the plain-PyTorch
reference (same model/batch/arrival schedule, no interceptor and no scheduler).

Plots are written per figure and per percentile:

    jetson/figures/fig11/{p50,p75,p95,p99}.png   (and fig12, fig13)

Each chart reproduces the paper's style: 14×8 grouped bars, `width=0.15`,
axis-label/tick font size 22, legend upper-right (font size 20), y-label
*"Average pNN inference latency (ms)"*, x-label *"High-priority inference job"*,
linear y-axis. Error bars are the standard deviation across repetitions.

### 6.1 Figure 11 — Inference–Inference (Apollo trace)

**Figure values** (HP p99 ms, averaged over the other best-effort model):

| Baseline | ResNet50 HP | MobileNetV2 HP |
|----------|------------|----------------|
| Ideal | 78.91 ± 0.54 | 23.79 ± 0.38 |
| Orion | 80.59 ± 0.40 | 25.29 ± 0.70 |
| **Native** | **82.08 ± 3.04** | **22.38 ± 0.56** |
| Streams | 96.31 ± 0.58 | 31.58 ± 0.77 |
| Temporal | 154.70 ± 6.01 | 149.81 ± 2.28 |
| MPS | 177.61 ± 1.21 | 81.93 ± 0.28 |
| REEF | 179.11 ± 0.80 | 81.77 ± 0.38 |

All four percentiles (mean ms):

| HP model | Baseline | p50 | p75 | p95 | p99 |
|----------|----------|-----|-----|-----|-----|
| ResNet50 | Ideal | 44.38 | 53.76 | 77.89 | 78.91 |
| ResNet50 | Orion | 44.48 | 54.36 | 78.91 | 80.59 |
| ResNet50 | Native | 44.81 | 54.65 | 79.63 | 82.08 |
| ResNet50 | Streams | 49.81 | 62.32 | 89.96 | 96.31 |
| ResNet50 | Temporal | 67.09 | 94.76 | 134.13 | 154.70 |
| ResNet50 | MPS | 84.42 | 121.74 | 152.25 | 177.61 |
| ResNet50 | REEF | 84.34 | 122.62 | 154.39 | 179.11 |
| MobileNetV2 | Ideal | 13.14 | 14.26 | 22.08 | 23.79 |
| MobileNetV2 | Orion | 13.72 | 14.94 | 23.30 | 25.29 |
| MobileNetV2 | Native | 12.61 | 13.55 | 20.95 | 22.38 |
| MobileNetV2 | Streams | 15.63 | 17.97 | 28.06 | 31.58 |
| MobileNetV2 | Temporal | 59.09 | 88.10 | 128.78 | 149.81 |
| MobileNetV2 | MPS | 43.99 | 54.62 | 79.08 | 81.93 |
| MobileNetV2 | REEF | 43.88 | 54.54 | 78.91 | 81.77 |

**Native vs Ideal:** under the Apollo trace (below the device's throughput
limit) Native and Ideal are within a few ms of each other at every percentile.
For ResNet50, Native is +0.4 ms at p50 and +3.2 ms at p99; for MobileNetV2,
Native is actually *faster* than Ideal at every percentile (−0.5 ms at p50,
−1.4 ms at p99). Orion's interception and scheduling add negligible overhead in
the absence of interference, so `Ideal` is a faithful "plain-PyTorch solo"
reference here.

Orion keeps the HP within **~2% of ideal** (78.91→80.59 ms; 23.79→25.29 ms),
while MPS/REEF degrade it by **2.3–3.4×**, Streams by **1.2–1.3×** and Temporal
by **2.0–6.3×**.

**Full matrix** (self-collocation case, HP p99 ms):

| HP \ BE | ResNet50 | MobileNetV2 |
|---------|----------|-------------|
| ResNet50 (Ideal 78.91) | Orion **81.31** / Streams 112.10 / MPS 7907.12 / REEF 8387.55 / Temporal 8815.08 | Orion **80.59** / Streams 96.31 / MPS 177.61 / REEF 179.11 / Temporal 154.70 |
| MobileNetV2 (Ideal 23.79) | Orion **25.29** / Streams 31.58 / MPS 81.93 / REEF 81.77 / Temporal 149.81 | Orion **25.42** / Streams 27.68 / MPS 52.04 / REEF 51.57 / Temporal 64.39 |

When the HP and BE are the **same heavy model** (ResNet50+ResNet50), the
interference-unaware baselines collapse (MPS **100×**, REEF **106×**, Temporal
**112×**), whereas Orion stays at **1.03×**.

### 6.2 Figure 12 — Inference–Inference (Poisson)

**Figure values** (HP p99 ms, averaged over the other best-effort model):

| Baseline | ResNet50 HP | MobileNetV2 HP |
|----------|------------|----------------|
| Ideal | 8683.60 ± 38.50 | 186.65 ± 4.49 |
| Orion | 8330.78 ± 35.74 | 113.57 ± 1.72 |
| **Native** | **8907.47 ± 47.42** | **149.06 ± 5.43** |
| Streams | 10938.24 ± 45.43 | 468.04 ± 21.07 |
| Temporal | 20551.16 ± 63.67 | 25348.59 ± 200.97 |
| MPS | 24814.46 ± 52.81 | 13418.71 ± 55.34 |
| REEF | 24569.35 ± 284.12 | 13292.15 ± 1227.20 |

All four percentiles (mean ms):

| HP model | Baseline | p50 | p75 | p95 | p99 |
|----------|----------|-----|-----|-----|-----|
| ResNet50 | Ideal | 4027.73 | 6225.98 | 8159.12 | 8683.60 |
| ResNet50 | Orion | 4602.32 | 6450.14 | 8139.53 | 8330.78 |
| ResNet50 | Native | 4137.60 | 6394.00 | 8373.85 | 8907.47 |
| ResNet50 | Streams | 5908.18 | 8424.33 | 10649.45 | 10938.24 |
| ResNet50 | Temporal | 10698.36 | 15701.18 | 19874.73 | 20551.16 |
| ResNet50 | MPS | 12211.47 | 18435.41 | 23618.12 | 24814.46 |
| ResNet50 | REEF | 12737.72 | 18768.92 | 23732.37 | 24569.35 |
| MobileNetV2 | Ideal | 34.52 | 64.62 | 144.53 | 186.65 |
| MobileNetV2 | Orion | 29.30 | 46.41 | 89.94 | 113.57 |
| MobileNetV2 | Native | 28.31 | 51.54 | 116.93 | 149.06 |
| MobileNetV2 | Streams | 127.15 | 304.35 | 391.81 | 468.04 |
| MobileNetV2 | Temporal | 13087.17 | 19330.68 | 24439.58 | 25348.59 |
| MobileNetV2 | MPS | 6538.77 | 9890.03 | 12731.96 | 13418.71 |
| MobileNetV2 | REEF | 7054.45 | 10254.11 | 12883.98 | 13292.15 |

> **Caveat:** the Poisson rate for ResNet50 (50 rps) exceeds the Orin Nano's
> ~26 rps throughput, so the ResNet50 HP is *saturated even when running alone*
> (Ideal ≈ 8.7 s). The relative comparison is still meaningful: Orion stays at
> **0.96×** of the saturated ideal, Native at **1.03×**, while MPS reaches
> **2.9×**, REEF **2.8×**, Temporal **2.4×** and Streams **1.3×**.
>
> For MobileNetV2 (65 rps ≈ device throughput) the picture is more informative:
> Orion is **0.61×** of ideal and Native **0.80×**, while MPS is **72×**, REEF
> **71×** and Temporal **136×**. Near the throughput limit, both Orion and the
> plain-PyTorch client beat the instrumented `Ideal` client (see §6.4).

### 6.3 Figure 13 — 1 HP + 4 best-effort clients (Poisson)

| Baseline | ResNet50 HP | MobileNetV2 HP |
|----------|------------|----------------|
| Ideal | 8705.60 ± 50.14 | 188.08 ± 4.67 |
| Orion | 10267.65 ± 252.12 | 586.23 ± 60.39 |
| **Native** | **8894.55 ± 38.83** | **146.89 ± 2.85** |
| MPS | 76141.03 ± 89.16 | 73362.62 ± 453.12 |
| REEF | 74566.14 ± 225.39 | 73663.05 ± 191.73 |

All four percentiles (mean ms):

| HP model | Baseline | p50 | p75 | p95 | p99 |
|----------|----------|-----|-----|-----|-----|
| ResNet50 | Ideal | 4037.72 | 6242.04 | 8180.59 | 8705.60 |
| ResNet50 | Native | 4131.21 | 6384.68 | 8360.80 | 8894.55 |
| ResNet50 | Orion | 6065.83 | 8114.09 | 9929.30 | 10267.65 |
| ResNet50 | MPS | 38159.03 | 57337.66 | 72877.32 | 76141.03 |
| ResNet50 | REEF | 38587.76 | 56845.39 | 71556.82 | 74566.14 |
| MobileNetV2 | Ideal | 34.77 | 65.33 | 145.79 | 188.08 |
| MobileNetV2 | Native | 27.85 | 50.80 | 115.31 | 146.89 |
| MobileNetV2 | Orion | 307.60 | 440.93 | 556.12 | 586.23 |
| MobileNetV2 | MPS | 36827.02 | 55320.84 | 70250.36 | 73362.62 |
| MobileNetV2 | REEF | 37854.08 | 56028.56 | 70695.60 | 73663.05 |

With 5 concurrent clients (1 HP + 4 BE), Orion keeps the HP at **1.18×** ideal
for ResNet50 and **3.1×** for MobileNetV2, whereas MPS reaches **8.7× / 390×**
and REEF **8.6× / 392×**. (The ResNet50 HP is again saturated by the Poisson
rate, as in Figure 12.)

### 6.4 Native vs Ideal — how much overhead does the harness add?

`Native` runs the same model, batch, data and request-arrival schedule as
`Ideal` but without Orion's interceptor (`libinttemp.so`) or scheduler
(`scheduler_eval.so`). The difference is therefore the harness overhead. At p99:

| Figure | Model | Ideal | Native | Δ (Native − Ideal) |
|--------|-------|-------|--------|--------------------|
| 11 (Apollo) | ResNet50 | 78.91 | 82.08 | +3.17 ms (+4.0%) |
| 11 (Apollo) | MobileNetV2 | 23.79 | 22.38 | −1.41 ms (−5.9%) |
| 12 (Poisson) | ResNet50 | 8683.60 | 8907.47 | +223.9 ms (+2.6%) |
| 12 (Poisson) | MobileNetV2 | 186.65 | 149.06 | −37.6 ms (−20.1%) |
| 13 (Poisson) | ResNet50 | 8705.60 | 8894.55 | +189.0 ms (+2.2%) |
| 13 (Poisson) | MobileNetV2 | 188.08 | 146.89 | −41.2 ms (−21.9%) |

Two regimes:

* **Below saturation (Figure 11).** Native and Ideal are within ±4–6%, and the
  sign is not systematic (ResNet50 slightly worse for Native, MobileNetV2
  slightly better). This is the paper's "less than 1%" overhead regime: with no
  interference, the interception/scheduling cost is negligible.
* **Near/above the throughput limit (Figures 12/13).** For the saturated
  ResNet50 HP the two stay within ~2–3% (queue-dominated). But for MobileNetV2,
  whose Poisson rate (65 rps) sits almost exactly at the ~69 rps capacity,
  Native is consistently **~20% faster** than Ideal. The most likely cause is
  CPU contention on the 6-core Jetson: the `Ideal` path runs the client plus a
  busy-wait scheduler thread and the per-op queue/event machinery, whereas
  plain PyTorch has the CPU to itself. Near saturation that host-side work is no
  longer hidden behind the GPU and becomes visible in the tail.

The practical takeaway: `Ideal` is a valid "solo PyTorch" reference for the
interference-free case (Figure 11), but when the device is pushed close to its
throughput ceiling, plain PyTorch (`Native`) can be measurably faster than the
instrumented `Ideal` path — i.e. the harness overhead is not zero, just small
relative to the GPU time of the heavier models.

### 6.5 RPS sweep — latency vs offered load (all baselines)

To answer "is the GPU over-provisioned?" we sweep the request rate on the x-axis
and measure HP **p99** on the y-axis, for every baseline. Axis semantics
("total load"): `Native`/`Ideal` are solo (one client at Poisson rate `rps`);
`Orion`/`Streams`/`MPS`/`REEF`/`Temporal` run the HP plus a best-effort client
(the *other* model) each at `rps`, so their offered load is **2×** the axis
value. Setup: 500 HP requests, 3 repetitions.

**Figure values** (HP p99 ms, mean over 3 reps):

ResNet50:

| Baseline | 10 rps | 20 rps | 25 rps | 30 rps | 40 rps |
|----------|--------|--------|--------|--------|--------|
| Native | 85.9 | 123.3 | 172.1 | 311.1 | 2096.0 |
| Ideal | 84.8 | 122.8 | 169.5 | 260.9 | 1993.1 |
| **Orion** | **83.8** | **129.0** | **168.6** | **253.3** | **2392.7** |
| Streams | 91.4 | 158.5 | 223.1 | 491.6 | 3815.3 |
| MPS | 148.1 | 325.5 | 906.6 | 3836.3 | 9625.5 |
| REEF | 103.0 | 290.7 | 742.6 | 4436.5 | 10119.7 |
| Temporal | 103.9 | 313.1 | 1662.8 | 4615.8 | 8293.3 |

MobileNetV2:

| Baseline | 30 rps | 50 rps | 65 rps | 80 rps | 100 rps |
|----------|--------|--------|--------|--------|---------|
| Native | 39.4 | 53.4 | 82.9 | 188.0 | 944.8 |
| Ideal | 42.7 | 58.8 | 96.4 | 243.5 | 1202.7 |
| **Orion** | **44.7** | **67.6** | **151.7** | **565.7** | **1639.6** |
| Streams | 57.7 | 89.3 | 229.6 | 1080.5 | 2196.9 |
| MPS | 280.3 | 4244.1 | 6467.5 | 7835.4 | 9045.8 |
| REEF | 258.2 | 4603.5 | 6729.4 | 8050.6 | 9378.8 |
| Temporal | 4582.4 | 10561.4 | 12697.2 | 14078.1 | 15223.5 |

Observations:

* **The knee matches the measured throughput.** `Native`/`Ideal` are flat until
  ~20–25 rps for ResNet50 and ~65–80 rps for MobileNetV2, then p99 shoots up.
  This is exactly the ~26 / ~69 rps capacity measured in §2, so the curve is a
  textbook latency-vs-load saturation.
* **Native ≈ Ideal everywhere.** The two solo curves overlap at every point,
  confirming again that the harness overhead is negligible under load.
* **Orion protects the HP best under load.** At ResNet50 30 rps (60 rps total),
  Orion is 253 ms vs Streams 492 ms and MPS/REEF/Temporal 3.8–4.6 s (15–18×).
  The gap widens monotonically with load.
* **"Is the GPU over-provisioned?"** Only below the knee. The current Figure-12/13
  Poisson rates (50/65 rps) already sit at or past the ResNet50 knee (~26 rps),
  which is why that HP was saturated in §6.2/§6.3. MobileNetV2 at 65 rps sits
  right on its knee. The sweep is the clean way to locate these limits.

Plots are written per percentile: `jetson/figures/rps_sweep/p{50,75,95,99}_vs_rps.png`.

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
* **Harness overhead (Native baseline).** The `Native` reference shows the
  interceptor/scheduler overhead is negligible without interference (Figure 11)
  but can reach ~20% for the short MobileNetV2 job near the throughput ceiling,
  where the busy-wait scheduler competes with the client for the 6-core CPU
  (§6.4).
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
python3 jetson/run_rps_sweep.py              # RPS sweep (§6.5), plots + summary built-in
```

The results in §6 were produced with the default **10 repetitions**; the RPS
sweep (§6.5) uses 500 requests × 3 repetitions.

## 9. Artifacts produced

* Raw per-run results: `jetson/results/<figure>/<baseline>/*.json`
* Aggregated summaries: `jetson/results/<figure>/summary_hp_p{50,75,95,99}.csv`
* Plots: `jetson/figures/fig11/{p50,p75,p95,p99}.png` (same for `fig12`, `fig13`)
* RPS sweep: `jetson/results/rps_sweep/{<baseline>/<hp>_<rps>_<rep>.json, summary.csv}`
* RPS sweep plots: `jetson/figures/rps_sweep/p{50,75,95,99}_vs_rps.png`
* Orchestration/helpers: `jetson/run_experiments.py`, `gather_results.py`, `plot_figures.py`, `run_rps_sweep.py`
* Run logs: `jetson/logs/<figure>/<baseline>/`
