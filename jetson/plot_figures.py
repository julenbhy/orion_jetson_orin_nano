#!/usr/bin/env python3
"""
Plot reproductions of Orion figures 11, 12 and 13, following the format of the
paper's own plotting scripts (artifact_evaluation/fig10/plot_latency.py and
h100_results/inf_inf_updated/plot_latency.py):

  * figsize (14, 8)
  * grouped bars, 0.15 width for six bars (shrunk if there are more)
  * font size 22 for axis labels/ticks, 20 for the legend
  * ylabel "Average pNN inference latency (ms)"
  * xlabel "High-priority inference job"
  * legend in the upper-right, single column
  * error bars = standard deviation
  * linear y-axis (as in the paper)

One directory is produced per figure, with one plot per percentile (latency and
slowdown vs Native):

  jetson/figures/fig11/{p50,p75,p95,p99}.png
  jetson/figures/fig11/{slowdown_p50,slowdown_p75,slowdown_p95,slowdown_p99}.png
  (same for fig12, fig13)

Run after `gather_results.py`:
  python3 jetson/gather_results.py
  python3 jetson/plot_figures.py
"""

import os
import glob
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

JETSON_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(JETSON_DIR, "results")
OUT = os.path.join(JETSON_DIR, "figures")
os.makedirs(OUT, exist_ok=True)

MODELS = ["resnet50", "mobilenet_v2"]
MODEL_LABEL = {"resnet50": "ResNet50", "mobilenet_v2": "MobileNetV2"}

# Baseline order follows the paper's convention (Ideal last, Orion before it),
# with the plain-PyTorch reference ("Native") appended as an extra bar.
ORDER_2CLIENT = ["Temporal", "Streams", "MPS", "REEF", "Orion", "Ideal", "Native"]
ORDER_13 = ["MPS", "REEF", "Orion", "Ideal", "Native"]

PERCENTILES = (50, 75, 95, 99)

LABEL_FONT_SIZE = 22
LEGEND_FONT_SIZE = 20
BAR_LABEL_FONT_SIZE = 11
WIDTH = 0.15


def _lat_fmt(v):
    """Compact label for latency bars (1 decimal, or integer when >= 1000)."""
    return f"{v:.0f}" if v >= 1000 else f"{v:.1f}"


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        try:
            return json.load(f)
        except Exception:
            return None


def pct_of(rec, pct):
    if rec is None:
        return None
    for k in (f"p{pct}_latency", f"p{pct}-latency-0"):
        if k in rec:
            return float(rec[k])
    return None


def rep_files(figure, baseline, hp, be, be_tag=None):
    key = be_tag if be_tag else be
    pattern = os.path.join(RESULTS, figure, baseline, f"{key}_{hp}_*_hp.json")

    def run_index(path):
        m = re.search(r"_(\d+)_hp\.json$", os.path.basename(path))
        return int(m.group(1)) if m else 0

    return sorted(glob.glob(pattern), key=run_index)


def hp_values(figure, baseline, hp, be, pct, be_tag=None):
    vals = []
    for path in rep_files(figure, baseline, hp, be, be_tag):
        v = pct_of(load(path), pct)
        if v is not None:
            vals.append(v)
    return vals


def collect_2client(figure, pct):
    data = {b: {} for b in ORDER_2CLIENT}
    for hp in MODELS:
        data["Native"][hp] = hp_values(figure, "native", hp, hp, pct)
    for hp in MODELS:
        data["Ideal"][hp] = hp_values(figure, "ideal", hp, hp, pct)
    for b in ["Temporal", "Streams", "MPS", "REEF", "Orion"]:
        for hp in MODELS:
            allv = []
            for be in MODELS:
                if be == hp:
                    continue
                allv += hp_values(figure, b.lower(), hp, be, pct)
            data[b][hp] = allv
    return data


def collect_13(pct):
    data = {b: {} for b in ORDER_13}
    for hp in MODELS:
        data["Native"][hp] = hp_values("fig13", "native", hp, hp, pct)
    for hp in MODELS:
        data["Ideal"][hp] = hp_values("fig13", "ideal", hp, hp, pct)
    for b in ["MPS", "REEF", "Orion"]:
        for hp in MODELS:
            other = "mobilenet_v2" if hp == "resnet50" else "resnet50"
            data[b][hp] = hp_values("fig13", b.lower(), hp, hp, pct, be_tag=f"4x{other}")
    return data


def grouped_bar(data, order, path, pct):
    order = [b for b in order if any(data[b][hp] for hp in MODELS)]
    n = len(order)
    if n == 0:
        print("no data for", path)
        return

    means = {b: [] for b in order}
    errs = {b: [] for b in order}
    for b in order:
        for hp in MODELS:
            v = data[b][hp]
            means[b].append(np.mean(v) if v else 0.0)
            errs[b].append(np.std(v) if len(v) > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(MODELS))
    # Keep the paper's 0.15 width for the original 6 bars, but shrink it when an
    # extra baseline (Native) makes the group wider than the tick spacing.
    bar_w = min(WIDTH, 0.9 / n)
    for method_id, method in enumerate(order):
        bars = ax.bar(x + bar_w * method_id, means[method], bar_w,
                      label=method, yerr=errs[method], align="edge")
        ax.bar_label(bars, fmt=_lat_fmt, fontsize=BAR_LABEL_FONT_SIZE, padding=2)

    x_tick_positions = x + bar_w * n / 2
    ax.set_xticks(ticks=x_tick_positions,
                  labels=[MODEL_LABEL[m] for m in MODELS], fontsize=LABEL_FONT_SIZE)
    plt.yticks(fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(f"Average p{pct} inference latency (ms)", fontsize=LABEL_FONT_SIZE)
    ax.set_xlabel("High-priority inference job", fontsize=LABEL_FONT_SIZE)

    plt.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    plt.legend(handles, labels, loc="upper right", ncol=1, fontsize=LEGEND_FONT_SIZE)

    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("saved", path)


def slowdown_bar(data, order, path, pct):
    """Grouped bars of slowdown vs Native (baseline_time / native_time, >1 = slower)."""
    if "Native" not in data:
        return
    native_mean = {hp: np.mean(data["Native"][hp]) for hp in MODELS if data["Native"][hp]}
    order = [b for b in order if b != "Native" and any(data[b][hp] for hp in MODELS)]
    n = len(order)
    if n == 0:
        return

    means = {b: [] for b in order}
    for b in order:
        for hp in MODELS:
            v = data[b][hp]
            nm = native_mean.get(hp)
            means[b].append(np.mean(v) / nm if (v and nm) else 0.0)

    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(MODELS))
    bar_w = min(WIDTH, 0.9 / n)
    for method_id, method in enumerate(order):
        bars = ax.bar(x + bar_w * method_id, means[method], bar_w, label=method, align="edge")
        ax.bar_label(bars, fmt="%.2f", fontsize=BAR_LABEL_FONT_SIZE, padding=2)

    # Native is the reference (slowdown = 1.0).
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.5)

    x_tick_positions = x + bar_w * n / 2
    ax.set_xticks(ticks=x_tick_positions,
                  labels=[MODEL_LABEL[m] for m in MODELS], fontsize=LABEL_FONT_SIZE)
    plt.yticks(fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(f"Slowdown vs Native (p{pct})", fontsize=LABEL_FONT_SIZE)
    ax.set_xlabel("High-priority inference job", fontsize=LABEL_FONT_SIZE)

    plt.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    plt.legend(handles, labels, loc="upper right", ncol=1, fontsize=LEGEND_FONT_SIZE)

    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("saved", path)


def main():
    for figure in ("fig11", "fig12"):
        outdir = os.path.join(OUT, figure)
        os.makedirs(outdir, exist_ok=True)
        for pct in PERCENTILES:
            data = collect_2client(figure, pct)
            grouped_bar(data, ORDER_2CLIENT, os.path.join(outdir, f"p{pct}.png"), pct)
            slowdown_bar(data, ORDER_2CLIENT, os.path.join(outdir, f"slowdown_p{pct}.png"), pct)

    outdir = os.path.join(OUT, "fig13")
    os.makedirs(outdir, exist_ok=True)
    for pct in PERCENTILES:
        data = collect_13(pct)
        grouped_bar(data, ORDER_13, os.path.join(outdir, f"p{pct}.png"), pct)
        slowdown_bar(data, ORDER_13, os.path.join(outdir, f"slowdown_p{pct}.png"), pct)


if __name__ == "__main__":
    main()
