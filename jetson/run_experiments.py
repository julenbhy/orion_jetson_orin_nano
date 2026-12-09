#!/usr/bin/env python3
"""
Reproduce Orion (EuroSys'24) figures 11, 12 and 13 on an NVIDIA Jetson Orin Nano.

Scope:
  * Models: ResNet50 + MobileNetV2 (batch size 4, inference only).
  * Figure 11: Inference-Inference (Apollo trace).
  * Figure 12: Inference-Inference (Poisson).
  * Figure 13: 1 HP + 4 best-effort clients (4x the "other" model).
  * Baselines (fig 11/12): Ideal, Temporal, Streams, MPS, REEF, Orion.
  * Baselines (fig 13):     Ideal, MPS, REEF, Orion.

Scale: 1000 high-priority requests, 10 repetitions (configurable via --reps /
--hp_iters), matching the paper's figures but reduced from 6240/9200 requests.

Raw per-run results are written to <repo>/jetson/results/<figure>/<baseline>/.
Run from anywhere; every path is derived from the location of this file and from
the Python interpreter / PyTorch installation in use.

Usage:
  python3 jetson/run_experiments.py --smoke           # quick sanity check
  python3 jetson/run_experiments.py                   # full matrix
  python3 jetson/run_experiments.py --only orion,reef # subset of baselines
"""

import argparse
import glob
import json
import os
import subprocess
import sys

import torch

# ----------------------------------------------------------------------------
# Paths (derived, not hardcoded)
# ----------------------------------------------------------------------------
JETSON_DIR = os.path.dirname(os.path.abspath(__file__))          # .../jetson
REPO_ROOT = os.path.dirname(JETSON_DIR)                          # repo root
VENV_PY = sys.executable                                          # this interpreter

LIBINT = os.path.join(REPO_ROOT, "src", "cuda_capture", "libinttemp.so")

# PyTorch bundles cuDNN / cuBLAS under <site-packages>/nvidia/...; the Orion
# interceptor needs them in LD_PRELOAD so dlsym(RTLD_NEXT, ...) can resolve the
# real functions.
_SITE = os.path.dirname(os.path.dirname(torch.__file__))


def _find_lib(pattern):
    hits = sorted(glob.glob(os.path.join(_SITE, "nvidia", "**", pattern), recursive=True),
                  key=len)
    if not hits:
        raise FileNotFoundError(
            f"Could not find '{pattern}' under {os.path.join(_SITE, 'nvidia')}")
    return hits[0]


CUDNN = _find_lib("libcudnn.so.*")
CUBLASLT = _find_lib("libcublasLt.so.*")
CUBLAS = _find_lib("libcublas.so.*")
LD_PRELOAD = ":".join([LIBINT, CUDNN, CUBLASLT, CUBLAS])

KERNEL_DIR = os.path.join(REPO_ROOT, "benchmarking", "model_kernels", "jetson")
APOLLO_TRACE_FULL = os.path.join(REPO_ROOT, "artifact_evaluation", "fig10",
                                 "inter_arrival_times.json")
LAUNCH_JOBS = os.path.join(REPO_ROOT, "benchmarking", "launch_jobs.py")
BASELINES_MAIN = os.path.join(REPO_ROOT, "related", "baselines", "main.py")

RESULTS_DIR = os.path.join(JETSON_DIR, "results")

# ----------------------------------------------------------------------------
# Model / experiment parameters
# ----------------------------------------------------------------------------
MODELS = {
    "resnet50":     {"name": "resnet50",     "kernel": "resnet50_4_fwd",     "num_kernels": 107},
    "mobilenet_v2": {"name": "mobilenet_v2", "kernel": "mobilenetv2_4_fwd", "num_kernels": 88},
}
# Request rates (requests/sec) from the paper's Table 3.
UNIFORM_RPS = {"resnet50": 80, "mobilenet_v2": 100}   # fig 11 best-effort
POISSON_RPS = {"resnet50": 50, "mobilenet_v2": 65}    # fig 12 / fig 13

BE_ITERS = 10000000       # best-effort runs until the HP client finishes
MAX_BE_DURATION = {"resnet50": 480000, "mobilenet_v2": 300000}  # ns (throttling)
REEF_DEPTH = 12

MODEL_PAIRS = [
    ("resnet50", "resnet50"),
    ("resnet50", "mobilenet_v2"),
    ("mobilenet_v2", "resnet50"),
    ("mobilenet_v2", "mobilenet_v2"),
]  # (be, hp)

# Per-baseline scale. Order matters (fast baselines run first).
BASELINE_SCALE = {
    "native":   {"figures": ("fig11", "fig12", "fig13")},
    "ideal":    {"figures": ("fig11", "fig12", "fig13")},
    "orion":    {"figures": ("fig11", "fig12", "fig13")},
    "mps":      {"figures": ("fig11", "fig12", "fig13")},
    "streams":  {"figures": ("fig11", "fig12")},
    "reef":     {"figures": ("fig11", "fig12", "fig13")},
    "temporal": {"figures": ("fig11", "fig12")},
}


# ----------------------------------------------------------------------------
# Config builders
# ----------------------------------------------------------------------------
def _client(model, num_iters, rps, uniform, input_file=None):
    args = {"model_name": MODELS[model]["name"], "batchsize": 4, "rps": rps,
            "uniform": uniform, "dummy_data": True, "train": False}
    if input_file is not None:
        args["input_file"] = input_file
    return {"arch": MODELS[model]["name"],
            "kernel_file": os.path.join(KERNEL_DIR, MODELS[model]["kernel"]),
            "num_kernels": MODELS[model]["num_kernels"],
            "num_iters": num_iters, "args": args}


def be_client(model, distribution):
    if distribution == "uniform":
        return _client(model, BE_ITERS, UNIFORM_RPS[model], True)
    return _client(model, BE_ITERS, POISSON_RPS[model], False)


def hp_client(model, distribution, hp_iters, apollo_trace_full):
    if distribution == "apollo":
        return _client(model, hp_iters, 0, True, input_file=apollo_trace_full)
    return _client(model, hp_iters, POISSON_RPS[model], False)


def json_2client(figure, be, hp, hp_iters, apollo_trace_full):
    if figure == "fig11":
        return [be_client(be, "uniform"), hp_client(hp, "apollo", hp_iters, apollo_trace_full)]
    return [be_client(be, "poisson"), hp_client(hp, "poisson", hp_iters, apollo_trace_full)]


def json_ideal(figure, hp, hp_iters, apollo_trace_full):
    dist = "apollo" if figure == "fig11" else "poisson"
    return [hp_client(hp, dist, hp_iters, apollo_trace_full)]


def json_5client(hp, hp_iters):
    other = "mobilenet_v2" if hp == "resnet50" else "resnet50"
    return [be_client(other, "poisson") for _ in range(4)] + [hp_client(hp, "poisson", hp_iters, None)]


def yaml_config(figure, hp, be_models, policy, hp_iters, apollo_trace_1000):
    distribution = {"fig11": "trace", "fig12": "poisson", "fig13": "poisson"}[figure]
    models = {}
    for i, m in enumerate([hp] + list(be_models)):
        models[f"model{i}"] = {"mode": "eval", "name": m}

    def rps(m):
        return UNIFORM_RPS[m] if figure == "fig11" else POISSON_RPS[m]

    return {
        "policy": policy,
        "models": models,
        "shared_config": {"distribution": distribution, "trace_path": apollo_trace_1000,
                          "pin_memory": True, "seed": 42},
        "resnet50": {"arch": "resnet50", "batch_size": 4,
                     "num_iterations": hp_iters if hp == "resnet50" else BE_ITERS,
                     "request_rate": rps("resnet50")},
        "mobilenet_v2": {"arch": "mobilenet_v2", "batch_size": 4,
                         "num_iterations": hp_iters if hp == "mobilenet_v2" else BE_ITERS,
                         "request_rate": rps("mobilenet_v2")},
    }


def make_truncated_trace(n):
    """The MPS/Streams baselines read the trace in full; truncate it to `n`
    entries so the reduced-scale run stays short. Written next to this script
    (gitignored via the repo's *.json rule)."""
    with open(APOLLO_TRACE_FULL) as f:
        data = json.load(f)
    out = os.path.join(JETSON_DIR, f"apollo_trace_{n}.json")
    with open(out, "w") as f:
        json.dump(data[:n], f)
    return out


def write_tmp_cfg(obj, suffix):
    import yaml
    d = os.path.join(JETSON_DIR, "configs", "_tmp")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, suffix)
    if suffix.endswith(".json"):
        json.dump(obj, open(p, "w"))
    else:
        yaml.safe_dump(obj, open(p, "w"))
    return p


# ----------------------------------------------------------------------------
# Runners
# ----------------------------------------------------------------------------
def _env(native=False):
    e = os.environ.copy()
    if native:
        # Plain PyTorch: do not preload the Orion interceptor.
        e.pop("LD_PRELOAD", None)
    else:
        e["LD_PRELOAD"] = LD_PRELOAD
    e["PYTHONPATH"] = REPO_ROOT
    return e


def run_launch_jobs(baseline, cfg_obj, run_id, log_dir, max_be_duration):
    cfg = write_tmp_cfg(cfg_obj, f"{run_id}.json")
    native = baseline == "native"
    if native:
        cmd = [VENV_PY, LAUNCH_JOBS, "--algo", "orion", "--config_file", cfg, "--native"]
    else:
        algo = {"ideal": "orion", "orion": "orion", "reef": "reef", "temporal": "sequential"}[baseline]
        cmd = [VENV_PY, LAUNCH_JOBS, "--algo", algo, "--config_file", cfg]
        if algo == "reef":
            cmd += ["--reef_depth", str(REEF_DEPTH)]
        elif baseline == "orion":
            cmd += ["--orion_max_be_duration", str(max_be_duration)]

    scratch = os.path.join(log_dir, "scratch")
    os.makedirs(scratch, exist_ok=True)
    for f in ("client_0.json", "client_1.json", "client_2.json", "client_3.json", "client_4.json"):
        p = os.path.join(scratch, f)
        if os.path.exists(p):
            os.remove(p)

    n_clients = 1 if baseline in ("ideal", "native") else len(cfg_obj)
    hp_tid = n_clients - 1

    with open(os.path.join(log_dir, f"{run_id}.log"), "w") as logf:
        proc = subprocess.run(cmd, cwd=scratch, env=_env(native), stdout=logf, stderr=subprocess.STDOUT)

    out = {}
    hp_file = os.path.join(scratch, f"client_{hp_tid}.json")
    if os.path.exists(hp_file):
        out["hp"] = json.load(open(hp_file))
    if baseline not in ("ideal", "native"):
        if n_clients == 2:
            bf = os.path.join(scratch, "client_0.json")
            if os.path.exists(bf):
                out["be"] = json.load(open(bf))
        elif n_clients == 5:
            ths = [json.load(open(os.path.join(scratch, f"client_{i}.json")))["throughput"]
                   for i in range(4) if os.path.exists(os.path.join(scratch, f"client_{i}.json"))]
            if ths:
                out["be"] = {"throughput": sum(ths)}
    return proc.returncode, out


def run_baselines_main(figure, policy, hp, be_models, cfg_obj, run_id, log_dir, hp_iters):
    stem = run_id
    cfg = write_tmp_cfg(cfg_obj, f"{stem}.yaml")
    cmd = [VENV_PY, BASELINES_MAIN, "--config", cfg, "--log", os.path.join(log_dir, stem + ".log")]
    cwd = os.path.join(REPO_ROOT, "related", "baselines")
    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nvidia-mps"
    env["CUDA_MPS_LOG_DIRECTORY"] = "/tmp/nvidia-log"
    with open(os.path.join(log_dir, stem + ".txt"), "w") as logf:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    out = {}
    json_path = os.path.join(log_dir, stem + ".log.json")
    if os.path.exists(json_path):
        out = json.load(open(json_path))
        os.remove(json_path)
    return proc.returncode, out


def mps_daemon(start=True):
    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nvidia-mps"
    env["CUDA_MPS_LOG_DIRECTORY"] = "/tmp/nvidia-log"
    if start:
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=False)
    else:
        subprocess.run("echo quit | nvidia-cuda-mps-control", shell=True, env=env, check=False)


def result_path(figure, baseline, be, hp, run_id, which):
    return os.path.join(RESULTS_DIR, figure, baseline, f"{be}_{hp}_{run_id}_{which}.json")


def save_result(figure, baseline, be, hp, run_id, which, data):
    p = result_path(figure, baseline, be, hp, run_id, which)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(data, open(p, "w"))


_REQUIRED_HP_KEYS = ("p50_latency", "p75_latency", "p95_latency", "p99_latency")


def done(figure, baseline, be, hp, run_id):
    path = result_path(figure, baseline, be, hp, run_id, "hp")
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            rec = json.load(f)
    except Exception:
        return False
    # Results produced before p75 was recorded are re-run, so a 10-repetition
    # sweep has a consistent p50/p75/p95/p99 set in every file.
    return all(k in rec for k in _REQUIRED_HP_KEYS)


# ----------------------------------------------------------------------------
# Per-figure drivers
# ----------------------------------------------------------------------------
def run_2client_figure(figure, baseline, hp_iters, reps, apollo_full, apollo_1000):
    log_dir = os.path.join(JETSON_DIR, "logs", figure, baseline)
    os.makedirs(log_dir, exist_ok=True)

    if baseline in ("ideal", "native"):
        for hp in ("resnet50", "mobilenet_v2"):
            for r in range(reps):
                if done(figure, baseline, hp, hp, r):
                    print(f"[skip] {figure}/{baseline}/{hp}/{r}", flush=True); continue
                print(f"[run ] {figure}/{baseline}/{hp}/{r}", flush=True)
                rc, out = run_launch_jobs(baseline, json_ideal(figure, hp, hp_iters, apollo_full),
                                          f"{hp}_{r}", log_dir, 0)
                if rc != 0:
                    print(f"[FAIL rc={rc}] {figure}/{baseline}/{hp}/{r}", flush=True); continue
                for w, d in out.items():
                    save_result(figure, baseline, hp, hp, r, w, d)
        return

    if baseline in ("orion", "reef", "temporal"):
        for be, hp in MODEL_PAIRS:
            for r in range(reps):
                if done(figure, baseline, be, hp, r):
                    print(f"[skip] {figure}/{baseline}/{be}_{hp}/{r}", flush=True); continue
                print(f"[run ] {figure}/{baseline}/{be}_{hp}/{r}", flush=True)
                rc, out = run_launch_jobs(baseline, json_2client(figure, be, hp, hp_iters, apollo_full),
                                          f"{be}_{hp}_{r}", log_dir, MAX_BE_DURATION[be])
                if rc != 0:
                    print(f"[FAIL rc={rc}] {figure}/{baseline}/{be}_{hp}/{r}", flush=True); continue
                for w, d in out.items():
                    save_result(figure, baseline, be, hp, r, w, d)
        return

    # mps / streams
    policy = "MPS" if baseline == "mps" else "Streams"
    if baseline == "mps":
        mps_daemon(True)
    try:
        for be, hp in MODEL_PAIRS:
            for r in range(reps):
                if done(figure, baseline, be, hp, r):
                    print(f"[skip] {figure}/{baseline}/{be}_{hp}/{r}", flush=True); continue
                print(f"[run ] {figure}/{baseline}/{be}_{hp}/{r}", flush=True)
                cfg = yaml_config(figure, hp, [be], policy, hp_iters, apollo_1000)
                rc, out = run_baselines_main(figure, policy, hp, [be], cfg, f"{be}_{hp}_{r}", log_dir, hp_iters)
                if rc != 0:
                    print(f"[FAIL rc={rc}] {figure}/{baseline}/{be}_{hp}/{r}", flush=True); continue
                hp_norm, be_norm = {}, {}
                for k, v in out.items():
                    if k.endswith("-0") or k == "duration":
                        hp_norm[k[:-2].replace("-", "_") if k.endswith("-0") else k] = v
                    elif k.endswith("-1"):
                        be_norm[k[:-2].replace("-", "_")] = v
                save_result(figure, baseline, be, hp, r, "hp", hp_norm)
                save_result(figure, baseline, be, hp, r, "be", be_norm)
    finally:
        if baseline == "mps":
            mps_daemon(False)


def run_fig13(baseline, hp_iters, reps, apollo_full, apollo_1000):
    log_dir = os.path.join(JETSON_DIR, "logs", "fig13", baseline)
    os.makedirs(log_dir, exist_ok=True)

    if baseline in ("ideal", "native"):
        for hp in ("resnet50", "mobilenet_v2"):
            for r in range(reps):
                if done("fig13", baseline, hp, hp, r):
                    print(f"[skip] fig13/{baseline}/{hp}/{r}", flush=True); continue
                print(f"[run ] fig13/{baseline}/{hp}/{r}", flush=True)
                rc, out = run_launch_jobs(baseline, json_ideal("fig13", hp, hp_iters, apollo_full),
                                          f"{hp}_{r}", log_dir, 0)
                if rc != 0:
                    print(f"[FAIL rc={rc}] fig13/{baseline}/{hp}/{r}", flush=True); continue
                for w, d in out.items():
                    save_result("fig13", baseline, hp, hp, r, w, d)
        return

    if baseline in ("orion", "reef"):
        for hp in ("resnet50", "mobilenet_v2"):
            other = "mobilenet_v2" if hp == "resnet50" else "resnet50"
            be_tag = f"4x{other}"
            for r in range(reps):
                if done("fig13", baseline, be_tag, hp, r):
                    print(f"[skip] fig13/{baseline}/{hp}_{be_tag}/{r}", flush=True); continue
                print(f"[run ] fig13/{baseline}/{hp}_{be_tag}/{r}", flush=True)
                rc, out = run_launch_jobs(baseline, json_5client(hp, hp_iters), f"{hp}_{be_tag}_{r}",
                                          log_dir, MAX_BE_DURATION[other])
                if rc != 0:
                    print(f"[FAIL rc={rc}] fig13/{baseline}/{hp}_{be_tag}/{r}", flush=True); continue
                for w, d in out.items():
                    save_result("fig13", baseline, be_tag, hp, r, w, d)
        return

    if baseline == "mps":
        mps_daemon(True)
        try:
            for hp in ("resnet50", "mobilenet_v2"):
                other = "mobilenet_v2" if hp == "resnet50" else "resnet50"
                be_tag = f"4x{other}"
                for r in range(reps):
                    if done("fig13", "mps", be_tag, hp, r):
                        print(f"[skip] fig13/mps/{hp}_{be_tag}/{r}", flush=True); continue
                    print(f"[run ] fig13/mps/{hp}_{be_tag}/{r}", flush=True)
                    cfg = yaml_config("fig13", hp, [other] * 4, "MPS", hp_iters, apollo_1000)
                    rc, out = run_baselines_main("fig13", "MPS", hp, [other] * 4, cfg,
                                                 f"{hp}_{be_tag}_{r}", log_dir, hp_iters)
                    if rc != 0:
                        print(f"[FAIL rc={rc}] fig13/mps/{hp}_{be_tag}/{r}", flush=True); continue
                    hp_norm = {k[:-2].replace("-", "_"): v for k, v in out.items() if k.endswith("-0")}
                    save_result("fig13", "mps", be_tag, hp, r, "hp", hp_norm)
        finally:
            mps_daemon(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="comma-separated baselines")
    ap.add_argument("--figures", type=str, default=None, help="comma-separated (fig11,fig12,fig13)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--hp_iters", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing")
    args = ap.parse_args()

    reps = args.reps
    hp_iters = args.hp_iters
    if args.smoke:
        reps, hp_iters = 1, 30

    apollo_full = APOLLO_TRACE_FULL
    apollo_1000 = make_truncated_trace(hp_iters)

    order = ["native", "ideal", "orion", "mps", "streams", "reef", "temporal"]
    if args.only:
        wanted = set(args.only.split(","))
        order = [b for b in order if b in wanted]

    for baseline in order:
        figures = BASELINE_SCALE[baseline]["figures"]
        if args.figures:
            wanted_figs = set(args.figures.split(","))
            figures = tuple(f for f in figures if f in wanted_figs)
        for figure in figures:
            if figure in ("fig11", "fig12"):
                run_2client_figure(figure, baseline, hp_iters, reps, apollo_full, apollo_1000)
            else:
                run_fig13(baseline, hp_iters, reps, apollo_full, apollo_1000)

    print("DONE")


if __name__ == "__main__":
    main()
