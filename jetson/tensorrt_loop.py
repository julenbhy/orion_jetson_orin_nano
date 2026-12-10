#!/usr/bin/env python3
"""
TensorRT inference loop for the RPS sweep (single HP client).

Same open-loop timing structure as `native_loop`/`imagenet_loop`, but runs a
pre-built TensorRT engine (fp32 NCHW, batch 4) via the TensorRT Python API
instead of a PyTorch model. Uses PyTorch only for CUDA buffer management.

Run with a Python that has `tensorrt` (the JetPack system Python's package,
made visible via PYTHONPATH) plus `torch` and `numpy`.

Writes `client_<tid>.json` with p50/p75/p95/p99 into the current directory.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import tensorrt as trt

ENGINE_DIR = os.environ.get("TRT_ENGINE_DIR", "/home/cloudlab/tensorrt_engines/tensorrt")


def load_engine(path):
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    with open(path, "rb") as f:
        data = f.read()
    if not data:
        raise RuntimeError(f"engine file is empty: {path}")
    return runtime.deserialize_cuda_engine(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="resnet50 | mobilenet_v2")
    ap.add_argument("--batchsize", type=int, default=4)
    ap.add_argument("--num_iters", type=int, required=True)
    ap.add_argument("--rps", type=float, default=0.0)
    ap.add_argument("--tid", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.set_num_threads(1)

    engine_path = os.path.join(ENGINE_DIR, f"{args.model}_opt4.engine")
    engine = load_engine(engine_path)
    ctx = engine.create_execution_context()

    iname = oname = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            iname = name
        else:
            oname = name
    ishape = tuple(engine.get_tensor_shape(iname))
    oshape = tuple(engine.get_tensor_shape(oname))

    # Pinned host input reused for every request (same as the other clients).
    host_input = torch.rand(list(ishape), dtype=torch.float32, pin_memory=True)
    d_in = torch.empty(list(ishape), dtype=torch.float32, device="cuda")
    d_out = torch.empty(list(oshape), dtype=torch.float32, device="cuda")
    ctx.set_tensor_address(iname, d_in.data_ptr())
    ctx.set_tensor_address(oname, d_out.data_ptr())

    stream = torch.cuda.Stream()  # non-default stream (avoids TRT default-stream sync)

    if args.rps > 0:
        sleep_times = np.random.exponential(scale=1.0 / args.rps, size=args.num_iters)
    else:
        sleep_times = [0.0] * args.num_iters

    timings = []
    start = time.time()
    next_startup = time.time()
    batch_idx = 0

    while batch_idx < args.num_iters:
        cur_time = time.time()
        if cur_time >= next_startup:
            with torch.cuda.stream(stream):
                d_in.copy_(host_input, non_blocking=True)  # async H2D on `stream`
                ctx.execute_async_v3(stream.cuda_stream)   # async inference on `stream`
            stream.synchronize()
            req_time = time.time() - next_startup
            timings.append(req_time)
            if batch_idx >= 10:
                next_startup += sleep_times[batch_idx]
            else:
                next_startup = time.time()
            batch_idx += 1
            if batch_idx == 10:
                next_startup = time.time()
                start = time.time()
            dur = next_startup - time.time()
            if dur > 0:
                while time.time() < next_startup:
                    time.sleep(0.001)
        else:
            time.sleep(0.001)

    total_time = time.time() - start

    timings = sorted(timings[10:])
    p50 = np.percentile(timings, 50)
    p75 = np.percentile(timings, 75)
    p95 = np.percentile(timings, 95)
    p99 = np.percentile(timings, 99)
    data = {
        "p50_latency": float(p50 * 1000),
        "p75_latency": float(p75 * 1000),
        "p95_latency": float(p95 * 1000),
        "p99_latency": float(p99 * 1000),
        "throughput": float((batch_idx - 10) / total_time),
    }
    with open(f"client_{args.tid}.json", "w") as f:
        json.dump(data, f)
    print(f"Client {args.tid} finished! p50: {p50 * 1000:.2f} ms, "
          f"p75: {p75 * 1000:.2f} ms, p95: {p95 * 1000:.2f} ms, p99: {p99 * 1000:.2f} ms")


if __name__ == "__main__":
    main()
