# Running Orion on the NVIDIA Jetson Orin Nano

This document describes how to build and run the Orion artifact on an
**NVIDIA Jetson Orin Nano** (JetPack 7 / CUDA 13 / PyTorch 2.x), and how to
reproduce **Figures 11, 12 and 13** of the EuroSys'24 paper.

The changes in this fork are *portability-only*: build paths for the system
cuDNN, the SM count (132 → 8), a best-effort CPU affinity, optional BERT/
Transformer-XL imports, and disabling torch 2.x autograd worker threads. Orion's
scheduling algorithm and interceptors are unchanged.

---

## 1. Scope

| Figure | Section | Experiment | Baselines |
|--------|---------|------------|-----------|
| 11 | §6.2.3 | Inference–Inference (Apollo trace) | Ideal, Temporal, Streams, MPS, REEF, Orion |
| 12 | §6.2.3 | Inference–Inference (Poisson) | Ideal, Temporal, Streams, MPS, REEF, Orion |
| 13 | §6.3 | 1 HP + 4 best-effort clients (Poisson) | Ideal, MPS, REEF, Orion |

* **Models:** ResNet50 and MobileNetV2 (batch 4, inference only). BERT and
  Transformer-XL require the NVIDIA DeepLearningExamples repo and are not used.
* **Native (extra reference):** plain PyTorch with the same model, batch size and
  request-arrival schedule, but **without** Orion's interceptor
  (`libinttemp.so`) or scheduler (`scheduler_eval.so`). It is not a paper
  baseline; it is included to measure the harness/Orion overhead against
  unmodified PyTorch. It is the first baseline to run, and `--only native`
  runs just it.
* **Scale:** 1000 high-priority requests, 10 repetitions (reduced from the
  paper's 6240/9200 for tractability).
* **Training:** not exercised (out of scope for this reproduction).

---

## 2. Repo location

The Orion code hardcodes the path `~/orion` (an inherited convention from the
original repository, which expects to be cloned to `/root/orion` or `~/orion`).
Clone this repo to `~/orion`, or symlink it:

```bash
git clone https://github.com/julenbhy/orion_jetson_orin_nano.git ~/orion
# or, if you cloned it elsewhere:
ln -sfn "$(pwd)" ~/orion
```

All commands below assume the repo is reachable at `~/orion`.

---

## 3. Prerequisites

* Jetson Orin Nano, JetPack 7 (L4T R39.x), CUDA 13.x, cuDNN 9.
* Python 3.12 with PyTorch 2.x built for aarch64 (the `nvidia` pip wheels bundle
  cuDNN/cuBLAS, which the interceptor needs in `LD_PRELOAD`).

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision numpy pandas matplotlib pyyaml
```

> `numpy`, `pandas`, `matplotlib` and `pyyaml` are only needed by the
> aggregation/plotting scripts.

---

## 4. Build

```bash
cd orion_jetson_orin_nano
bash compile.sh
```

This builds `src/cuda_capture/libinttemp.so` and `src/scheduler/scheduler_eval.so`.
The `Makefile`s already point at the system cuDNN
(`/usr/include/aarch64-linux-gnu`, `/usr/lib/aarch64-linux-gnu`).

---

## 5. Quick smoke test

```bash
python3 jetson/run_experiments.py --smoke
```

Runs 1 repetition of 30 HP requests per configuration (all baselines, including
the extra `native` reference, across Figures 11/12/13). Expect a couple of
minutes and no `[FAIL ...]` lines.

To test a subset:

```bash
python3 jetson/run_experiments.py --smoke --only orion,reef --figures fig11
```

---

## 6. Full run

```bash
python3 jetson/run_experiments.py
```

This runs the whole matrix (Native, Ideal, Orion, MPS, Streams, REEF, Temporal ×
the 4 model pairs, plus the 5-client Figure 13), 1000 HP requests × 10 reps. On
the Orin Nano this takes **~1.5–2.5 hours**. Progress is printed to stdout; raw
results go under `jetson/results/`.

Options:

```bash
python3 jetson/run_experiments.py --reps 10 --hp_iters 1000     # defaults
python3 jetson/run_experiments.py --only mps,reef,orion        # subset of baselines
python3 jetson/run_experiments.py --figures fig11              # subset of figures
```

### Replicating the paper's exact scale

The script uses a single `--hp_iters` for all three figures, but the paper used
a different number of requests per figure:

* **Figure 11 (Apollo trace)** → `6240` high-priority requests
* **Figures 12 & 13 (Poisson)** → `9200` high-priority requests

To replicate those exact trace lengths, run it in two passes:

```bash
python3 jetson/run_experiments.py --figures fig11 --hp_iters 6240
python3 jetson/run_experiments.py --figures fig12,fig13 --hp_iters 9200
```

> **This takes many hours on the Jetson.** At the paper's scale the background
> client stays saturated and the interference-unaware baselines (MPS/REEF/
> Streams/Temporal) slow each HP request dramatically, so a full pass at 6240 /
> 9200 requests can run for **hours per baseline** (versus the ~30–45 min of the
> reduced 1000-request default). The `--reps`, `--only` and `--figures` flags can
> be combined to shrink this (e.g. `--only orion --reps 1`).

---

## 7. Aggregate and plot

```bash
python3 jetson/gather_results.py   # tables + summary_hp_p{50,75,95,99}.csv
python3 jetson/plot_figures.py     # jetson/figures/fig{11,12,13}/p{50,75,95,99}.png
```

---

## 8. Output layout

Everything is written **relative to the directory that contains the script**
(`jetson/`), i.e. `<repo>/jetson/`, regardless of the current working
directory:

```
<repo>/jetson/
  results/                              # raw per-run results
    <figure>/<baseline>/<be>_<hp>_<run>_hp.json
    <figure>/<baseline>/<be>_<hp>_<run>_be.json
    <figure>/summary_hp_p{50,75,95,99}.csv   # written by gather_results.py
  figures/                              # written by plot_figures.py
    fig11/p50.png  fig11/p75.png  fig11/p95.png  fig11/p99.png
    fig12/p50.png  fig12/p75.png  fig12/p95.png  fig12/p99.png
    fig13/p50.png  fig13/p75.png  fig13/p95.png  fig13/p99.png
  logs/
    <figure>/<baseline>/<run_id>.log     # stdout/stderr of each run
    <figure>/<baseline>/<run_id>.txt     # MPS / Streams runs
    <figure>/<baseline>/scratch/         # per-client JSON read by the runner
  configs/_tmp/                          # generated launch configs
  apollo_trace_<n>.json                  # truncated Apollo trace
```

`<figure>` is `fig11`, `fig12` or `fig13`; `<baseline>` is `native`, `ideal`,
`orion`, `mps`, `streams`, `reef` or `temporal`; `<be>`/`<hp>` are `resnet50` or
`mobilenet_v2` (Figure 13 uses `<be> = 4xresnet50` / `4xmobilenetv2`); `<run>`
is the repetition index. If the repo is reached through the `~/orion` symlink,
results land in `~/orion/jetson/results/`, i.e. in the real repo's
`jetson/results/`.

All of the above are gitignored (`jetson/.gitignore`), so runs never dirty the
working tree. A run whose `<be>_<hp>_<run>_hp.json` already exists is skipped,
so re-running the same command resumes instead of overwriting.

---

## 9. Expected results (headline)

HP p99 latency (ms), averaged over the other best-effort model:

**Figure 11 (Apollo):**

| Baseline | ResNet50 HP | MobileNetV2 HP |
|----------|------------|----------------|
| Ideal | ~79 | ~27 |
| Orion | ~81 | ~25 |
| Streams | ~106 | ~77 |
| MPS | ~181 | ~82 |
| REEF | ~199 | ~91 |
| Temporal | ~151 | ~148 |

**Figure 13 (5 clients, Poisson):**

| Baseline | ResNet50 HP | MobileNetV2 HP |
|----------|------------|----------------|
| Ideal | ~8666 | ~188 |
| Orion | ~9408 | ~234 |
| REEF | ~74709 | ~73648 |
| MPS | ~75865 | ~72190 |

Orion keeps the high-priority p99 essentially at ideal; the interference-unaware
baselines (MPS/REEF/Streams/Temporal) degrade it by 2×–100×.

---

## 10. Caveats

* **Hardware mismatch.** The paper used V100/A100/H100; the Orin Nano is a
  single 8-SM iGPU. Absolute latencies are not comparable to the paper.
* **Partial interception on PyTorch 2.x.** Elementwise/pooling kernels are
  launched through the CUDA driver API and are not intercepted, so those small
  kernels are not re-ordered by the scheduler.
* **Request-rate oversubscription (Figures 12/13).** The paper's Poisson rates
  (50/65 rps) exceed the Orin Nano's inference throughput (~26/69 rps), so the
  ResNet50 HP is saturated even when running alone.
