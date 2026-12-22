#!/usr/bin/env python3
"""
RPS sweep: HP latency (p50/p75/p95/p99) vs request rate, single HP client.

Runs ONE high-priority client at increasing Poisson request rates and plots the
HP latency percentiles vs RPS, for every baseline (Native, Ideal, Orion,
Streams, MPS, REEF, Temporal, TensorRT). There are no best-effort clients: each
baseline runs with a single HP client (the model being swept), so this isolates
each baseline's single-client overhead / behavior under load.

Usage:
  python3 jetson/run_rps_sweep.py           # full sweep, all baselines
  python3 jetson/run_rps_sweep.py --smoke   # tiny run for testing

Outputs:
  jetson/results/rps_sweep/<baseline>/<hp>_<rps>_<rep>.json
  jetson/results/rps_sweep/summary.csv
  jetson/results/rps_sweep/results.tex                          (LaTeX tables)
  jetson/figures/rps_sweep/p{50,75,95,99}_vs_rps.png            (linear y-axis)
  jetson/figures/rps_sweep/p{50,75,95,99}_vs_rps_log.png        (log y-axis)
  jetson/figures/rps_sweep/slowdown_{50,75,95,99}_vs_rps.png     (slowdown vs native)
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess

import numpy as np

from run_experiments import (
    APOLLO_TRACE_FULL,
    BE_ITERS,
    VENV_PY,
    _client,
    mps_daemon,
    run_baselines_main,
    run_launch_jobs,
)

JETSON_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(JETSON_DIR, "results", "rps_sweep")
OUT = os.path.join(JETSON_DIR, "figures", "rps_sweep")
LOGS = os.path.join(JETSON_DIR, "logs", "rps_sweep")

TENSORRT_LOOP = os.path.join(JETSON_DIR, "tensorrt_loop.py")
# JetPack's TensorRT Python package lives in the system dist-packages; make it
# visible to the venv interpreter that runs the TensorRT loop.
TRT_PYTHONPATH = "/usr/lib/python3.12/dist-packages"

MODEL_LABEL = {"resnet50": "ResNet50", "mobilenet_v2": "MobileNetV2"}
BASELINE_LABEL = {
    "native": "Native", "ideal": "Ideal", "orion": "Orion",
    "streams": "Streams", "mps": "MPS", "reef": "REEF", "temporal": "Temporal",
    "tensorrt": "TensorRT",
}
BASELINES = ["native", "ideal", "orion", "streams", "mps", "reef", "temporal", "tensorrt"]
MARKERS = {"native": "o", "ideal": "s", "orion": "^", "streams": "v",
           "mps": "<", "reef": ">", "temporal": "d", "tensorrt": "x"}

# Request rate (rps) swept per model (capacity: ResNet50 ~26, MobileNetV2 ~69).
RPS_POINTS = {
    "resnet50": [5, 10, 15, 20, 25, 30, 40],
    "mobilenet_v2": [20, 30, 40, 50, 65, 80, 100],
}
RPS_POINTS_SMOKE = {"resnet50": [10, 25], "mobilenet_v2": [40, 65]}

# TensorRT has much more headroom (ResNet50 ~160 rps, MobileNetV2 ~310 rps), so
# it sweeps the same base rates as the others plus these extra higher ones.
TENSORRT_EXTRA_RPS = {
    "resnet50": [60, 80, 100, 120, 150, 180, 220],
    "mobilenet_v2": [150, 200, 250, 300, 350, 400, 500],
}
TENSORRT_EXTRA_RPS_SMOKE = {"resnet50": [80], "mobilenet_v2": [200]}

PERCENTILES = ("p50", "p75", "p95", "p99")


def result_path(baseline, hp, rps, rep):
    return os.path.join(RESULTS, baseline, f"{hp}_{rps}_{rep}.json")


def done(baseline, hp, rps, rep):
    path = result_path(baseline, hp, rps, rep)
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            rec = json.load(f)
    except Exception:
        return False
    return "p99_latency" in rec


def yaml_single(hp, policy, rps, hp_iters):
    """Single-client yaml used by MPS / Streams (no best-effort client)."""
    return {
        "policy": policy,
        "models": {"model0": {"mode": "eval", "name": hp}},
        "shared_config": {
            "distribution": "poisson",
            "trace_path": APOLLO_TRACE_FULL,
            "pin_memory": True,
            "seed": 42,
        },
        "resnet50": {"arch": "resnet50", "batch_size": 4,
                     "num_iterations": hp_iters if hp == "resnet50" else BE_ITERS,
                     "request_rate": rps},
        "mobilenet_v2": {"arch": "mobilenet_v2", "batch_size": 4,
                         "num_iterations": hp_iters if hp == "mobilenet_v2" else BE_ITERS,
                         "request_rate": rps},
    }


def hp_from_baselines(out):
    """Extract the HP (tid 0) latency dict from a related/baselines result."""
    hp = {}
    for k, v in (out or {}).items():
        if k.endswith("-0"):
            hp[k[:-2].replace("-", "_")] = v
    return hp


def run_point(baseline, hp, rps, rep, hp_iters, log_dir):
    if done(baseline, hp, rps, rep):
        print(f"[skip] {baseline}/{hp}/{rps}/{rep}", flush=True)
        return True
    print(f"[run ] {baseline}/{hp}/{rps}/{rep}", flush=True)
    run_id = f"{hp}_{rps}_{rep}"

    if baseline in ("native", "ideal", "orion", "reef", "temporal"):
        # Single HP client (no BE), Poisson arrivals at `rps`.
        cfg_obj = [_client(hp, hp_iters, rps, False)]
        rc, out = run_launch_jobs(baseline, cfg_obj, run_id, log_dir, 0)
        hp_data = out.get("hp")
    elif baseline in ("mps", "streams"):
        policy = "MPS" if baseline == "mps" else "Streams"
        cfg = yaml_single(hp, policy, rps, hp_iters)
        rc, out = run_baselines_main("fig12", policy, hp, [], cfg, run_id, log_dir, hp_iters)
        hp_data = hp_from_baselines(out)
    elif baseline == "tensorrt":
        scratch = os.path.join(log_dir, "scratch")
        os.makedirs(scratch, exist_ok=True)
        cfile = os.path.join(scratch, "client_0.json")
        if os.path.exists(cfile):
            os.remove(cfile)
        env = os.environ.copy()
        env["PYTHONPATH"] = TRT_PYTHONPATH
        cmd = [VENV_PY, TENSORRT_LOOP, "--model", hp,
               "--batchsize", "4", "--num_iters", str(hp_iters),
               "--rps", str(rps), "--tid", "0"]
        with open(os.path.join(log_dir, f"{run_id}.log"), "w") as logf:
            proc = subprocess.run(cmd, cwd=scratch, env=env, stdout=logf,
                                  stderr=subprocess.STDOUT)
        rc = proc.returncode
        hp_data = None
        if os.path.exists(cfile):
            with open(cfile) as f:
                hp_data = json.load(f)
    else:
        raise ValueError(f"unknown baseline {baseline}")

    if rc != 0 or not hp_data or "p99_latency" not in hp_data:
        print(f"[FAIL rc={rc}] {baseline}/{hp}/{rps}/{rep}", flush=True)
        return False

    path = result_path(baseline, hp, rps, rep)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(hp_data, f)
    return True


def existing_reps(baseline, hp, rps):
    pattern = os.path.join(RESULTS, baseline, f"{hp}_{rps}_*.json")
    idxs = []
    for path in glob.glob(pattern):
        m = re.search(r"_(\d+)\.json$", os.path.basename(path))
        if m:
            idxs.append(int(m.group(1)))
    return sorted(idxs)


def collect(baselines, hp_models):
    # curves[baseline][hp][metric][rps] = (mean, sd)
    curves = {}
    rows = []
    for baseline in baselines:
        for hp in hp_models:
            rps_values = set()
            for path in glob.glob(os.path.join(RESULTS, baseline, f"{hp}_*_*.json")):
                m = re.search(r"^" + re.escape(hp) + r"_(\d+)_\d+\.json$", os.path.basename(path))
                if m:
                    rps_values.add(int(m.group(1)))

            for rps in sorted(rps_values):
                vals = {m: [] for m in PERCENTILES}
                for rep in existing_reps(baseline, hp, rps):
                    with open(result_path(baseline, hp, rps, rep)) as f:
                        rec = json.load(f)
                    for m in PERCENTILES:
                        if f"{m}_latency" in rec:
                            vals[m].append(rec[f"{m}_latency"])

                row = {"baseline": baseline, "hp": hp, "rps": rps}
                for m in PERCENTILES:
                    v = vals[m]
                    mean = float(np.mean(v)) if v else None
                    sd = float(np.std(v)) if len(v) > 1 else 0.0
                    curves.setdefault(baseline, {}).setdefault(hp, {}).setdefault(m, {})[rps] = (mean, sd)
                    row[f"{m}_mean"] = mean
                    row[f"{m}_sd"] = sd
                rows.append(row)
    return curves, rows


def write_summary(rows):
    if not rows:
        return
    os.makedirs(RESULTS, exist_ok=True)
    fields = ["baseline", "hp", "rps"]
    fields += [f"{m}_{s}" for m in PERCENTILES for s in ("mean", "sd")]
    path = os.path.join(RESULTS, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print("saved", path)


def plot(curves, baselines, log_y=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    suffix = "_log" if log_y else ""
    hp_models = ["resnet50", "mobilenet_v2"]
    for metric in PERCENTILES:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, hp in zip(axes, hp_models):
            for baseline in baselines:
                data = curves.get(baseline, {}).get(hp, {}).get(metric, {})
                xs, ys, errs = [], [], []
                for x in sorted(data):
                    mean, sd = data[x]
                    if mean is None:
                        continue
                    xs.append(x)
                    ys.append(mean)
                    errs.append(sd)
                if xs:
                    ax.errorbar(xs, ys, yerr=errs, marker=MARKERS[baseline], capsize=3,
                                label=BASELINE_LABEL[baseline])
            ax.set_title(MODEL_LABEL[hp], fontsize=14)
            ax.set_xlabel("Request rate (rps)", fontsize=12)
            ax.set_ylabel(f"{metric} latency (ms)", fontsize=12)
            if log_y:
                ax.set_yscale("log")
            ax.grid(True, alpha=0.3, which="both")
            ax.legend(fontsize=9)
        title = f"{metric} latency vs request rate (single HP client)"
        if log_y:
            title += " [log scale]"
        fig.suptitle(title, fontsize=14)
        fig.tight_layout()
        path = os.path.join(OUT, f"{metric}_vs_rps{suffix}.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("saved", path)


def slowdown_plot(curves, baselines):
    """Slowdown of each baseline relative to native (baseline_time / native_time)."""
    if "native" not in baselines:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    hp_models = ["resnet50", "mobilenet_v2"]
    for metric in PERCENTILES:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, hp in zip(axes, hp_models):
            for baseline in baselines:
                if baseline == "native":
                    continue
                native = curves.get("native", {}).get(hp, {}).get(metric, {})
                data = curves.get(baseline, {}).get(hp, {}).get(metric, {})
                xs, ys = [], []
                for x in sorted(data):
                    if x not in native:
                        continue
                    n, b = native[x][0], data[x][0]
                    if n and b:
                        xs.append(x)
                        ys.append(b / n)
                if xs:
                    ax.plot(xs, ys, marker=MARKERS[baseline], label=BASELINE_LABEL[baseline])
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="native (ref)")
            ax.set_title(MODEL_LABEL[hp], fontsize=14)
            ax.set_xlabel("Request rate (rps)", fontsize=12)
            ax.set_ylabel(f"Slowdown vs native ({metric})", fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9)
        fig.suptitle(f"{metric} slowdown vs native (single HP client)", fontsize=14)
        fig.tight_layout()
        path = os.path.join(OUT, f"slowdown_{metric}_vs_rps.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("saved", path)


def write_latex(curves, baselines):
    """Write one LaTeX table per percentile (HP latency in ms)."""
    hp_models = ["resnet50", "mobilenet_v2"]
    # RPS points present per model (union across baselines).
    rps_per_hp = {}
    for hp in hp_models:
        vals = set()
        for b in baselines:
            for metric_data in curves.get(b, {}).get(hp, {}).values():
                vals.update(metric_data.keys())
        rps_per_hp[hp] = sorted(vals)

    lines = []
    for metric in PERCENTILES:
        r50 = rps_per_hp["resnet50"]
        mv2 = rps_per_hp["mobilenet_v2"]
        n50, nv = len(r50), len(mv2)
        lines.append("\\begin{table}[htbp]")
        lines.append("  \\centering")
        lines.append(f"  \\caption{{HP {metric} latency (ms) vs request rate (single HP client).}}")
        lines.append(f"  \\label{{tab:rps_sweep_{metric}}}")
        lines.append("  \\begin{tabular}{l" + " r" * n50 + " r" * nv + "}")
        lines.append("    \\hline")
        lines.append("    & \\multicolumn{" + str(n50) + "}{c}{ResNet50} & \\multicolumn{" + str(nv) + "}{c}{MobileNetV2} \\\\")
        hdr = "    Baseline"
        for x in r50:
            hdr += f" & {x}"
        for x in mv2:
            hdr += f" & {x}"
        lines.append(hdr + " \\\\")
        lines.append("    \\hline")
        for b in baselines:
            row = "    " + BASELINE_LABEL[b]
            for hp in hp_models:
                xs = r50 if hp == "resnet50" else mv2
                for x in xs:
                    v = curves.get(b, {}).get(hp, {}).get(metric, {}).get(x)
                    row += f" & {v[0]:.1f}" if (v and v[0] is not None) else " & "
            lines.append(row + " \\\\")
        lines.append("    \\hline")
        lines.append("  \\end{tabular}")
        lines.append("\\end{table}")
        lines.append("")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "results.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", default=",".join(BASELINES))
    ap.add_argument("--models", default="resnet50,mobilenet_v2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--hp_iters", type=int, default=500)
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing")
    args = ap.parse_args()

    baselines = args.baselines.split(",")
    models = args.models.split(",")
    reps, hp_iters = args.reps, args.hp_iters
    smoke = args.smoke
    if smoke:
        global RESULTS, OUT, LOGS
        # Keep smoke artifacts separate so a later full run is not polluted.
        RESULTS = RESULTS + "_smoke"
        OUT = OUT + "_smoke"
        LOGS = LOGS + "_smoke"
        reps, hp_iters = 1, 30

    for baseline in baselines:
        if baseline == "tensorrt":
            base = RPS_POINTS_SMOKE if smoke else RPS_POINTS
            extra = TENSORRT_EXTRA_RPS_SMOKE if smoke else TENSORRT_EXTRA_RPS
            points = {hp: list(base[hp]) + list(extra[hp]) for hp in base}
        else:
            points = RPS_POINTS_SMOKE if smoke else RPS_POINTS
        log_dir = os.path.join(LOGS, baseline)
        os.makedirs(log_dir, exist_ok=True)
        if baseline == "mps":
            mps_daemon(True)
        try:
            for hp in models:
                for rps in points[hp]:
                    for rep in range(reps):
                        run_point(baseline, hp, rps, rep, hp_iters, log_dir)
        finally:
            if baseline == "mps":
                mps_daemon(False)

    curves, rows = collect(baselines, models)
    write_summary(rows)
    plot(curves, baselines)              # linear y-axis
    plot(curves, baselines, log_y=True)  # log y-axis
    slowdown_plot(curves, baselines)     # slowdown vs native
    write_latex(curves, baselines)       # LaTeX tables
    print("DONE")


if __name__ == "__main__":
    main()
