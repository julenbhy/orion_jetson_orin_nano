#!/usr/bin/env python3
"""
Aggregate raw per-run Orion results into per-(baseline, hp) summaries used by
figures 11, 12 and 13.

Reads:  jetson/results/<figure>/<baseline>/<be>_<hp>_<run>_{hp,be}.json
Writes: jetson/results/<figure>/summary_hp_p{50,75,95,99}.csv and prints tables.

Run after `run_experiments.py`:
  python3 jetson/gather_results.py
"""

import os
import glob
import json
import re
import statistics

JETSON_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(JETSON_DIR, "results")

MODELS = ["resnet50", "mobilenet_v2"]
MODEL_LABEL = {"resnet50": "ResNet50", "mobilenet_v2": "MobileNetV2"}
BASELINE_LABEL = {
    "native": "Native", "ideal": "Ideal", "temporal": "Temporal",
    "streams": "Streams", "mps": "MPS", "reef": "REEF", "orion": "Orion",
}
ORDER_2CLIENT = ["Ideal", "Temporal", "Streams", "MPS", "REEF", "Orion", "Native"]
ORDER_13 = ["Ideal", "MPS", "REEF", "Orion", "Native"]

PERCENTILES = (50, 75, 95, 99)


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


def thr_of(rec):
    if rec is None:
        return None
    for k in ("throughput", "throughput-0"):
        if k in rec:
            return float(rec[k])
    return None


def rep_files(figure, baseline, hp, be, be_tag=None):
    """All per-run hp JSON files for this configuration, sorted by run index."""
    key = be_tag if be_tag else be
    pattern = os.path.join(RESULTS, figure, baseline, f"{key}_{hp}_*_hp.json")

    def run_index(path):
        m = re.search(r"_(\d+)_hp\.json$", os.path.basename(path))
        return int(m.group(1)) if m else 0

    return sorted(glob.glob(pattern), key=run_index)


def collect(figure, baseline, hp, be, be_tag=None):
    """Return ({pct: [values]}, [throughputs]) across all repetitions found."""
    pcts = {p: [] for p in PERCENTILES}
    thrs = []
    for path in rep_files(figure, baseline, hp, be, be_tag):
        rec = load(path)
        for p in PERCENTILES:
            v = pct_of(rec, p)
            if v is not None:
                pcts[p].append(v)
        v = thr_of(rec)
        if v is not None:
            thrs.append(v)
    return pcts, thrs


def summarize(vals):
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def fmt(m, s):
    if m is None:
        return "n/a"
    return f"{m:.2f}/{s:.2f}"


def fmt_pcts(pcts):
    out = ""
    for p in PERCENTILES:
        out += fmt(*summarize(pcts[p])).ljust(18)
    return out


def print_detail(figure):
    print(f"\n================ {figure.upper()} (detail) ================")
    header = f"{'baseline':<10} {'HP':<13} {'BE':<13}"
    header += "".join(f"p{p} (m/sd)".ljust(18) for p in PERCENTILES)
    print(header)

    for hp in MODELS:
        for label, baseline in (("Native", "native"), ("Ideal", "ideal")):
            pcts, _ = collect(figure, baseline, hp, hp)
            print(f"{label:<10} {MODEL_LABEL[hp]:<13} {'(alone)':<13} {fmt_pcts(pcts)}")

    for baseline in ("temporal", "streams", "mps", "reef", "orion"):
        for hp in MODELS:
            for be in MODELS:
                pcts, _ = collect(figure, baseline, hp, be)
                print(f"{BASELINE_LABEL[baseline]:<10} {MODEL_LABEL[hp]:<13} "
                      f"{MODEL_LABEL[be]:<13} {fmt_pcts(pcts)}")


def agg_2client(figure):
    agg = {p: {} for p in PERCENTILES}
    for hp in MODELS:
        for label, baseline in (("Native", "native"), ("Ideal", "ideal")):
            pcts, _ = collect(figure, baseline, hp, hp)
            for p in PERCENTILES:
                agg[p][(label, hp)] = summarize(pcts[p])

    for baseline in ("Temporal", "Streams", "MPS", "REEF", "Orion"):
        for hp in MODELS:
            merged = {p: [] for p in PERCENTILES}
            for be in MODELS:
                if be == hp:
                    continue
                pcts, _ = collect(figure, baseline.lower(), hp, be)
                for p in PERCENTILES:
                    merged[p] += pcts[p]
            for p in PERCENTILES:
                agg[p][(baseline, hp)] = summarize(merged[p])
    return agg


def agg_13():
    agg = {p: {} for p in PERCENTILES}
    for hp in MODELS:
        for label, baseline in (("Native", "native"), ("Ideal", "ideal")):
            pcts, _ = collect("fig13", baseline, hp, hp)
            for p in PERCENTILES:
                agg[p][(label, hp)] = summarize(pcts[p])

    for baseline in ("MPS", "REEF", "Orion"):
        for hp in MODELS:
            other = "mobilenet_v2" if hp == "resnet50" else "resnet50"
            pcts, _ = collect("fig13", baseline.lower(), hp, hp, be_tag=f"4x{other}")
            for p in PERCENTILES:
                agg[p][(baseline, hp)] = summarize(pcts[p])
    return agg


def print_and_save(figure, agg, order):
    for p in PERCENTILES:
        print(f"\n--- {figure} figure values (HP p{p} ms, avg over other BE model) ---")
        print("baseline".ljust(10) + "".join(MODEL_LABEL[m].ljust(16) for m in MODELS))
        for baseline in order:
            line = baseline.ljust(10)
            for hp in MODELS:
                line += fmt(*agg[p][(baseline, hp)]).ljust(16)
            print(line)

        csv = os.path.join(RESULTS, figure, f"summary_hp_p{p}.csv")
        os.makedirs(os.path.dirname(csv), exist_ok=True)
        with open(csv, "w") as f:
            f.write("baseline," + ",".join(MODEL_LABEL[m] for m in MODELS) + "\n")
            for baseline in order:
                vals = [agg[p][(baseline, hp)][0] for hp in MODELS]
                f.write(f"{baseline}," +
                        ",".join(f"{v:.3f}" if v is not None else "" for v in vals) + "\n")
        print("saved", csv)


def main():
    for figure in ("fig11", "fig12"):
        print_detail(figure)
        print_and_save(figure, agg_2client(figure), ORDER_2CLIENT)

    print(f"\n================ FIG13 (5-client) ================")
    print_and_save("fig13", agg_13(), ORDER_13)


if __name__ == "__main__":
    main()
