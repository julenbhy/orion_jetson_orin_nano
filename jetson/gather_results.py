#!/usr/bin/env python3
"""
Aggregate raw per-run Orion results into per-(baseline, hp) summaries used by
figures 11, 12 and 13.

Reads:  jetson/results/<figure>/<baseline>/<be>_<hp>_<run>_{hp,be}.json
Writes: jetson/results/<figure>/summary_hp_p99.csv and prints tables.

Run after `run_experiments.py`:
  python3 jetson/gather_results.py
"""

import os
import json
import statistics

JETSON_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(JETSON_DIR, "results")

MODELS = ["resnet50", "mobilenet_v2"]
MODEL_LABEL = {"resnet50": "ResNet50", "mobilenet_v2": "MobileNetV2"}
BASELINE_LABEL = {
    "ideal": "Ideal", "temporal": "Temporal", "streams": "Streams",
    "mps": "MPS", "reef": "REEF", "orion": "Orion",
}
ORDER_2CLIENT = ["Ideal", "Temporal", "Streams", "MPS", "REEF", "Orion"]
ORDER_13 = ["Ideal", "MPS", "REEF", "Orion"]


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


def p95_of(rec):
    if rec is None:
        return None
    for k in ("p95_latency", "p95-latency-0"):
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


def collect(figure, baseline, hp, be, be_tag=None):
    p99s, p95s, thrs = [], [], []
    key = be_tag if be_tag else be
    for r in range(6):
        rec = load(os.path.join(RESULTS, figure, baseline, f"{key}_{hp}_{r}_hp.json"))
        v = p99_of(rec)
        if v is not None:
            p99s.append(v)
        v = p95_of(rec)
        if v is not None:
            p95s.append(v)
        v = thr_of(rec)
        if v is not None:
            thrs.append(v)
    return p99s, p95s, thrs


def summarize(vals):
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def fmt(m, s):
    if m is None:
        return "n/a"
    return f"{m:.2f}/{s:.2f}"


def main():
    for figure in ("fig11", "fig12"):
        print(f"\n================ {figure.upper()} (2-client) ================")
        print(f"{'baseline':<10} {'HP':<13} {'BE':<13} {'p99 ms (m/sd)':<18} {'p95 ms (m/sd)':<18}")
        for hp in MODELS:
            m, s = summarize(collect(figure, "ideal", hp, hp)[0])
            print(f"{'Ideal':<10} {MODEL_LABEL[hp]:<13} {'(alone)':<13} {fmt(m, s):<18} "
                  f"{fmt(*summarize(collect(figure, 'ideal', hp, hp)[1])):<18}")
        for baseline in ("temporal", "streams", "mps", "reef", "orion"):
            for hp in MODELS:
                for be in MODELS:
                    p99s, p95s, _ = collect(figure, baseline, hp, be)
                    print(f"{BASELINE_LABEL[baseline]:<10} {MODEL_LABEL[hp]:<13} {MODEL_LABEL[be]:<13} "
                          f"{fmt(*summarize(p99s)):<18} {fmt(*summarize(p95s)):<18}")

        # Figure aggregation: per (baseline, hp) averaged over the OTHER be model
        print(f"\n--- {figure} figure values (HP p99 ms, avg over other BE model) ---")
        agg = {}
        for hp in MODELS:
            agg[("Ideal", hp)] = summarize(collect(figure, "ideal", hp, hp)[0])
        for baseline in ("Temporal", "Streams", "MPS", "REEF", "Orion"):
            for hp in MODELS:
                vals = []
                for be in MODELS:
                    if be == hp:
                        continue
                    vals += collect(figure, baseline.lower(), hp, be)[0]
                agg[(baseline, hp)] = summarize(vals)
        print("baseline".ljust(10) + "".join(MODEL_LABEL[m].ljust(16) for m in MODELS))
        for baseline in ORDER_2CLIENT:
            line = baseline.ljust(10)
            for hp in MODELS:
                m, s = agg[(baseline, hp)]
                line += fmt(m, s).ljust(16)
            print(line)
        csv = os.path.join(RESULTS, figure, "summary_hp_p99.csv")
        os.makedirs(os.path.dirname(csv), exist_ok=True)
        with open(csv, "w") as f:
            f.write("baseline," + ",".join(MODEL_LABEL[m] for m in MODELS) + "\n")
            for baseline in ORDER_2CLIENT:
                vals = [agg[(baseline, hp)][0] for hp in MODELS]
                f.write(f"{baseline}," + ",".join(f"{v:.3f}" if v is not None else "" for v in vals) + "\n")
        print("saved", csv)

    # Figure 13 (5-client)
    print(f"\n================ FIG13 (5-client) ================")
    agg = {}
    for hp in MODELS:
        agg[("Ideal", hp)] = summarize(collect("fig13", "ideal", hp, hp)[0])
    for baseline in ("MPS", "REEF", "Orion"):
        for hp in MODELS:
            other = "mobilenet_v2" if hp == "resnet50" else "resnet50"
            agg[(baseline, hp)] = summarize(collect("fig13", baseline.lower(), hp, hp, be_tag=f"4x{other}")[0])
    print("baseline".ljust(10) + "".join(MODEL_LABEL[m].ljust(16) for m in MODELS))
    for baseline in ORDER_13:
        line = baseline.ljust(10)
        for hp in MODELS:
            m, s = agg[(baseline, hp)]
            line += fmt(m, s).ljust(16)
        print(line)
    csv = os.path.join(RESULTS, "fig13", "summary_hp_p99.csv")
    os.makedirs(os.path.dirname(csv), exist_ok=True)
    with open(csv, "w") as f:
        f.write("baseline," + ",".join(MODEL_LABEL[m] for m in MODELS) + "\n")
        for baseline in ORDER_13:
            vals = [agg[(baseline, hp)][0] for hp in MODELS]
            f.write(f"{baseline}," + ",".join(f"{v:.3f}" if v is not None else "" for v in vals) + "\n")
    print("saved", csv)


if __name__ == "__main__":
    main()
