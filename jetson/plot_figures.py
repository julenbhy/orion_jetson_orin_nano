#!/usr/bin/env python3
"""
Plot reproductions of Orion figures 11, 12 and 13, following the format of the
paper's own plotting scripts (artifact_evaluation/fig10/plot_latency.py and
h100_results/inf_inf_updated/plot_latency.py):

  * figsize (14, 8)
  * grouped bars, width 0.15, align='edge'
  * font size 22 for axis labels/ticks, 20 for the legend
  * ylabel "Average p99 inference latency (ms)"
  * xlabel "High-priority inference job"
  * legend in the upper-left, single column
  * error bars = standard deviation
  * linear y-axis (as in the paper)

The metric is p99 (the paper reports p99 latency in Figures 11/12/13).

Run after `gather_results.py`:
  python3 jetson/plot_figures.py
Writes: jetson/figures/fig{11,12,13}.png
"""

import os
import json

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

# Baseline order follows the paper's convention (Ideal last, Orion before it).
ORDER_2CLIENT = ["Temporal", "Streams", "MPS", "REEF", "Orion", "Ideal"]
ORDER_13 = ["MPS", "REEF", "Orion", "Ideal"]

LABEL_FONT_SIZE = 22
LEGEND_FONT_SIZE = 20
WIDTH = 0.15


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        try:
            return json.load(f)
        except Exception:
            return None


def p99_of(rec):
    if rec is None:
        return None
    for k in ("p99_latency", "p99-latency-0"):
        if k in rec:
            return float(rec[k])
    return None


def hp_p99_values(figure, baseline, hp, be, be_tag=None):
    vals = []
    key = be_tag if be_tag else be
    for r in range(6):
        rec = load(os.path.join(RESULTS, figure, baseline, f"{key}_{hp}_{r}_hp.json"))
        v = p99_of(rec)
        if v is not None:
            vals.append(v)
    return vals


def collect_2client(figure):
    data = {b: {} for b in ORDER_2CLIENT}
    for hp in MODELS:
        data["Ideal"][hp] = hp_p99_values(figure, "ideal", hp, hp)
    for b in ["Temporal", "Streams", "MPS", "REEF", "Orion"]:
        for hp in MODELS:
            allv = []
            for be in MODELS:
                if be == hp:
                    continue
                allv += hp_p99_values(figure, b.lower(), hp, be)
            data[b][hp] = allv
    return data


def collect_13():
    data = {b: {} for b in ORDER_13}
    for hp in MODELS:
        data["Ideal"][hp] = hp_p99_values("fig13", "ideal", hp, hp)
    for b in ["MPS", "REEF", "Orion"]:
        for hp in MODELS:
            other = "mobilenet_v2" if hp == "resnet50" else "resnet50"
            data[b][hp] = hp_p99_values("fig13", b.lower(), hp, hp, be_tag=f"4x{other}")
    return data


def grouped_bar(data, order, path):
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
    for method_id, method in enumerate(order):
        ax.bar(x + WIDTH * method_id, means[method], WIDTH,
               label=method, yerr=errs[method], align="edge")

    x_tick_positions = x + WIDTH * n / 2
    ax.set_xticks(ticks=x_tick_positions,
                  labels=[MODEL_LABEL[m] for m in MODELS], fontsize=LABEL_FONT_SIZE)
    plt.yticks(fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel("Average p99 inference latency (ms)", fontsize=LABEL_FONT_SIZE)
    ax.set_xlabel("High-priority inference job", fontsize=LABEL_FONT_SIZE)

    plt.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    plt.legend(handles, labels, loc="upper left", ncol=1, fontsize=LEGEND_FONT_SIZE)

    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("saved", path)


def main():
    grouped_bar(collect_2client("fig11"), ORDER_2CLIENT, os.path.join(OUT, "fig11.png"))
    grouped_bar(collect_2client("fig12"), ORDER_2CLIENT, os.path.join(OUT, "fig12.png"))
    grouped_bar(collect_13(), ORDER_13, os.path.join(OUT, "fig13.png"))


if __name__ == "__main__":
    main()
