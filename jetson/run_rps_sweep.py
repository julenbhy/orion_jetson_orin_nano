#!/usr/bin/env python3
"""
RPS sweep: HP latency (p50/p75/p95/p99) vs request rate / load, all baselines.

Three modes (--mode):

  poisson  (default)  "total load" sweep of the Figure-12-style setup:
                      Native/Ideal are solo (one HP client at Poisson `rps`);
                      Orion/Streams/MPS/REEF/Temporal run HP + one best-effort
                      client (the *other* model) each at `rps` (2x total load).

  apollo              Figure-11-style sweep: the HP client follows the Apollo
                      inter-arrival trace scaled by a speedup factor (x axis =
                      x the original rate); collocated baselines add a uniform
                      best-effort client at the standard Figure-11 rate.

  multi_be            Figure-13-style sweep (1 HP + 4 best-effort clients): the
                      HP runs at its fixed Poisson rate and the x axis is the
                      per-BE request rate (all 4 BE share it). Baselines:
                      Orion, MPS, REEF (the collocation baselines of Fig. 13).

Everything is additive: each mode writes to its own results/plots directories
and does not touch the Figure 11/12/13 matrix.

Usage:
  python3 jetson/run_rps_sweep.py                          # poisson, all baselines
  python3 jetson/run_rps_sweep.py --mode apollo
  python3 jetson/run_rps_sweep.py --mode multi_be
  python3 jetson/run_rps_sweep.py --mode apollo --smoke    # tiny test run

Outputs (per mode; `rps_sweep` for poisson, `rps_sweep_<mode>` otherwise):
  jetson/results/<mode_dir>/<baseline>/<hp>_<x>_<rep>.json
  jetson/results/<mode_dir>/summary.csv
  jetson/figures/<mode_dir>/p{50,75,95,99}_vs_rps.png
"""

import argparse
import csv
import glob
import json
import os
import re

import numpy as np

from run_experiments import (
    APOLLO_TRACE_FULL,
    BE_ITERS,
    MAX_BE_DURATION,
    MODELS,
    POISSON_RPS,
    UNIFORM_RPS,
    _client,
    mps_daemon,
    run_baselines_main,
    run_launch_jobs,
    yaml_config,
)

JETSON_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(JETSON_DIR, "results", "rps_sweep")
OUT = os.path.join(JETSON_DIR, "figures", "rps_sweep")
LOGS = os.path.join(JETSON_DIR, "logs", "rps_sweep")

MODEL_LABEL = {"resnet50": "ResNet50", "mobilenet_v2": "MobileNetV2"}
BASELINE_LABEL = {
    "native": "Native", "ideal": "Ideal", "orion": "Orion",
    "streams": "Streams", "mps": "MPS", "reef": "REEF", "temporal": "Temporal",
}
OTHER = {"resnet50": "mobilenet_v2", "mobilenet_v2": "resnet50"}

MODE_BASELINES = {
    "poisson": ["native", "ideal", "orion", "streams", "mps", "reef", "temporal"],
    "apollo": ["native", "ideal", "orion", "streams", "mps", "reef", "temporal"],
    "multi_be": ["orion", "mps", "reef"],
}
MODE_XLABEL = {
    "poisson": "Request rate per client (rps)",
    "apollo": "Apollo trace speedup (x original rate)",
    "multi_be": "Best-effort rate per client (rps)",
}

# Per-client request rate swept per model (capacity: ResNet50 ~26, MobileNetV2 ~69).
RPS_POINTS = {
    "resnet50": [5, 10, 15, 20, 25, 30, 40],
    "mobilenet_v2": [20, 30, 40, 50, 65, 80, 100],
}
# Apollo trace speedup factors (1.0 = original, ~21 rps mean).
APOLLO_SPEEDUPS = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
# Best-effort rate per client (4 BE clients) for the Figure-13-style sweep.
BE_RATES = {
    "resnet50": [10, 20, 30, 40, 50, 65],      # BE = 4x MobileNetV2 (light)
    "mobilenet_v2": [5, 10, 15, 20, 25, 30],   # BE = 4x ResNet50 (heavy)
}

RPS_POINTS_SMOKE = {"resnet50": [10, 25], "mobilenet_v2": [40, 65]}
APOLLO_SPEEDUPS_SMOKE = [0.5, 2.0]
BE_RATES_SMOKE = {"resnet50": [20, 40], "mobilenet_v2": [10, 20]}

PERCENTILES = ("p50", "p75", "p95", "p99")
MARKERS = {"native": "o", "ideal": "s", "orion": "^", "streams": "v",
           "mps": "<", "reef": ">", "temporal": "d"}

_scaled_trace_cache = {}


def points_for(mode, hp, smoke):
    if mode == "apollo":
        return APOLLO_SPEEDUPS_SMOKE if smoke else APOLLO_SPEEDUPS
    table = RPS_POINTS if mode == "poisson" else BE_RATES
    smoke_table = RPS_POINTS_SMOKE if mode == "poisson" else BE_RATES_SMOKE
    return (smoke_table if smoke else table)[hp]


def result_path(baseline, hp, xstr, rep):
    return os.path.join(RESULTS, baseline, f"{hp}_{xstr}_{rep}.json")


def done(baseline, hp, xstr, rep):
    path = result_path(baseline, hp, xstr, rep)
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            rec = json.load(f)
    except Exception:
        return False
    return "p99_latency" in rec


def scaled_trace_path(speedup, hp_iters):
    """Apollo inter-arrival trace scaled by `speedup` (higher = faster arrivals)."""
    key = (speedup, hp_iters)
    if key not in _scaled_trace_cache:
        with open(APOLLO_TRACE_FULL) as f:
            trace = json.load(f)
        scaled = [t / speedup for t in trace[:hp_iters]]
        path = os.path.join(JETSON_DIR, "configs", f"_apollo_{speedup:g}_{hp_iters}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(scaled, f)
        _scaled_trace_cache[key] = path
    return _scaled_trace_cache[key]


def yaml_for_sweep(hp, be, policy, rps, hp_iters):
    """2-client Poisson yaml used by the `poisson` mode (MPS/Streams)."""
    return {
        "policy": policy,
        "models": {
            "model0": {"mode": "eval", "name": hp},
            "model1": {"mode": "eval", "name": be},
        },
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


def yaml_for_multibe(hp, be, be_rate, hp_iters):
    """5-client (1 HP + 4 BE) Poisson yaml used by the `multi_be` mode (MPS)."""
    models = {"model0": {"mode": "eval", "name": hp}}
    for i in range(1, 5):
        models[f"model{i}"] = {"mode": "eval", "name": be}
    return {
        "policy": "MPS",
        "models": models,
        "shared_config": {
            "distribution": "poisson",
            "trace_path": APOLLO_TRACE_FULL,
            "pin_memory": True,
            "seed": 42,
        },
        "resnet50": {"arch": "resnet50", "batch_size": 4,
                     "num_iterations": hp_iters if hp == "resnet50" else BE_ITERS,
                     "request_rate": POISSON_RPS["resnet50"] if hp == "resnet50" else be_rate},
        "mobilenet_v2": {"arch": "mobilenet_v2", "batch_size": 4,
                         "num_iterations": hp_iters if hp == "mobilenet_v2" else BE_ITERS,
                         "request_rate": POISSON_RPS["mobilenet_v2"] if hp == "mobilenet_v2" else be_rate},
    }


def hp_from_baselines(out):
    """Extract the HP (tid 0) latency dict from a related/baselines result."""
    hp = {}
    for k, v in (out or {}).items():
        if k.endswith("-0"):
            hp[k[:-2].replace("-", "_")] = v
    return hp


def run_point(mode, baseline, hp, x, rep, hp_iters, log_dir):
    xstr = f"{x:g}"
    if done(baseline, hp, xstr, rep):
        print(f"[skip] {mode}/{baseline}/{hp}/{xstr}/{rep}", flush=True)
        return True
    print(f"[run ] {mode}/{baseline}/{hp}/{xstr}/{rep}", flush=True)
    be = OTHER[hp]
    run_id = f"{hp}_{xstr}_{rep}"

    if mode == "poisson":
        rps = int(x)
        if baseline in ("native", "ideal"):
            cfg_obj = [_client(hp, hp_iters, rps, False)]
            rc, out = run_launch_jobs(baseline, cfg_obj, run_id, log_dir, 0)
            hp_data = out.get("hp")
        elif baseline in ("orion", "reef", "temporal"):
            cfg_obj = [_client(be, BE_ITERS, rps, False), _client(hp, hp_iters, rps, False)]
            rc, out = run_launch_jobs(baseline, cfg_obj, run_id, log_dir, MAX_BE_DURATION[be])
            hp_data = out.get("hp")
        elif baseline in ("mps", "streams"):
            policy = "MPS" if baseline == "mps" else "Streams"
            cfg = yaml_for_sweep(hp, be, policy, rps, hp_iters)
            rc, out = run_baselines_main("fig12", policy, hp, [be], cfg, run_id, log_dir, hp_iters)
            hp_data = hp_from_baselines(out)
        else:
            raise ValueError(f"unknown baseline {baseline}")

    elif mode == "apollo":
        trace = scaled_trace_path(x, hp_iters)
        if baseline in ("native", "ideal"):
            cfg_obj = [_client(hp, hp_iters, 0, True, input_file=trace)]
            rc, out = run_launch_jobs(baseline, cfg_obj, run_id, log_dir, 0)
            hp_data = out.get("hp")
        elif baseline in ("orion", "reef", "temporal"):
            cfg_obj = [_client(be, BE_ITERS, UNIFORM_RPS[be], True),
                       _client(hp, hp_iters, 0, True, input_file=trace)]
            rc, out = run_launch_jobs(baseline, cfg_obj, run_id, log_dir, MAX_BE_DURATION[be])
            hp_data = out.get("hp")
        elif baseline in ("mps", "streams"):
            policy = "MPS" if baseline == "mps" else "Streams"
            cfg = yaml_config("fig11", hp, [be], policy, hp_iters, trace)
            rc, out = run_baselines_main("fig11", policy, hp, [be], cfg, run_id, log_dir, hp_iters)
            hp_data = hp_from_baselines(out)
        else:
            raise ValueError(f"unknown baseline {baseline}")

    elif mode == "multi_be":
        be_rate = int(x)
        if baseline in ("orion", "reef"):
            cfg_obj = [_client(be, BE_ITERS, be_rate, False) for _ in range(4)] + \
                      [_client(hp, hp_iters, POISSON_RPS[hp], False)]
            rc, out = run_launch_jobs(baseline, cfg_obj, run_id, log_dir, MAX_BE_DURATION[be])
            hp_data = out.get("hp")
        elif baseline == "mps":
            cfg = yaml_for_multibe(hp, be, be_rate, hp_iters)
            rc, out = run_baselines_main("fig13", "MPS", hp, [be] * 4, cfg, run_id, log_dir, hp_iters)
            hp_data = hp_from_baselines(out)
        else:
            raise ValueError(f"unknown baseline {baseline}")

    else:
        raise ValueError(f"unknown mode {mode}")

    if rc != 0 or not hp_data or "p99_latency" not in hp_data:
        print(f"[FAIL rc={rc}] {mode}/{baseline}/{hp}/{xstr}/{rep}", flush=True)
        return False

    path = result_path(baseline, hp, xstr, rep)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(hp_data, f)
    return True


def existing_reps(baseline, hp, xstr):
    pattern = os.path.join(RESULTS, baseline, f"{hp}_{xstr}_*.json")
    idxs = []
    for path in glob.glob(pattern):
        m = re.search(r"_(\d+)\.json$", os.path.basename(path))
        if m:
            idxs.append(int(m.group(1)))
    return sorted(idxs)


def collect(baselines, hp_models):
    # curves[baseline][hp][metric][x] = (mean, sd)
    curves = {}
    rows = []
    for baseline in baselines:
        for hp in hp_models:
            xs = set()
            for path in glob.glob(os.path.join(RESULTS, baseline, f"{hp}_*.json")):
                m = re.search(r"^" + re.escape(hp) + r"_(.+)_(\d+)\.json$", os.path.basename(path))
                if m:
                    xs.add(float(m.group(1)))

            for x in sorted(xs):
                xstr = f"{x:g}"
                vals = {m: [] for m in PERCENTILES}
                for rep in existing_reps(baseline, hp, xstr):
                    with open(result_path(baseline, hp, xstr, rep)) as f:
                        rec = json.load(f)
                    for m in PERCENTILES:
                        if f"{m}_latency" in rec:
                            vals[m].append(rec[f"{m}_latency"])

                row = {"baseline": baseline, "hp": hp, "x": x}
                for m in PERCENTILES:
                    v = vals[m]
                    mean = float(np.mean(v)) if v else None
                    sd = float(np.std(v)) if len(v) > 1 else 0.0
                    curves.setdefault(baseline, {}).setdefault(hp, {}).setdefault(m, {})[x] = (mean, sd)
                    row[f"{m}_mean"] = mean
                    row[f"{m}_sd"] = sd
                rows.append(row)
    return curves, rows


def write_summary(rows):
    if not rows:
        return
    os.makedirs(RESULTS, exist_ok=True)
    fields = ["baseline", "hp", "x"]
    fields += [f"{m}_{s}" for m in PERCENTILES for s in ("mean", "sd")]
    path = os.path.join(RESULTS, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print("saved", path)


def plot(curves, baselines, xlabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    hp_models = ["resnet50", "mobilenet_v2"]
    for metric in PERCENTILES:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, hp in zip(axes, hp_models):
            for baseline in baselines:
                data = curves.get(baseline, {}).get(hp, {}).get(metric, {})
                if not data:
                    continue
                xs, ys, errs = [], [], []
                for x in sorted(data):
                    mean, sd = data[x]
                    if mean is None:
                        continue
                    xs.append(x)
                    ys.append(mean)
                    errs.append(sd)
                if not xs:
                    continue
                ax.errorbar(xs, ys, yerr=errs, marker=MARKERS[baseline], capsize=3,
                            label=BASELINE_LABEL[baseline])
            ax.set_title(MODEL_LABEL[hp], fontsize=14)
            ax.set_xlabel(xlabel, fontsize=12)
            ax.set_ylabel(f"{metric} latency (ms)", fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9)
        fig.suptitle(f"{metric} latency vs {xlabel.lower()}", fontsize=13)
        fig.tight_layout()
        path = os.path.join(OUT, f"{metric}_vs_rps.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["poisson", "apollo", "multi_be"], default="poisson")
    ap.add_argument("--baselines", default=None,
                    help="comma-separated baselines (default: mode-dependent)")
    ap.add_argument("--models", default="resnet50,mobilenet_v2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--hp_iters", type=int, default=500)
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing")
    args = ap.parse_args()

    mode = args.mode
    baselines = (args.baselines or ",".join(MODE_BASELINES[mode])).split(",")
    models = args.models.split(",")
    reps, hp_iters = args.reps, args.hp_iters
    smoke = args.smoke
    if smoke:
        reps, hp_iters = 1, 30

    global RESULTS, OUT, LOGS
    suffix = "_smoke" if smoke else ""
    base = "rps_sweep" if mode == "poisson" else f"rps_sweep_{mode}"
    RESULTS = os.path.join(JETSON_DIR, "results", base + suffix)
    OUT = os.path.join(JETSON_DIR, "figures", base + suffix)
    LOGS = os.path.join(JETSON_DIR, "logs", base + suffix)

    for baseline in baselines:
        log_dir = os.path.join(LOGS, baseline)
        os.makedirs(log_dir, exist_ok=True)
        if baseline == "mps":
            mps_daemon(True)
        try:
            for hp in models:
                for x in points_for(mode, hp, smoke):
                    for rep in range(reps):
                        run_point(mode, baseline, hp, x, rep, hp_iters, log_dir)
        finally:
            if baseline == "mps":
                mps_daemon(False)

    curves, rows = collect(baselines, models)
    write_summary(rows)
    plot(curves, baselines, MODE_XLABEL[mode])
    print("DONE")


if __name__ == "__main__":
    main()
