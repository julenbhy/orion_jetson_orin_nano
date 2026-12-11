#!/usr/bin/env python3
"""Plain-PyTorch (`native`) version of benchmark_suite/train_imagenet.py.

This is the `native` baseline used by jetson/run_experiments.py. It runs the
same model, batch size, dummy data and request-arrival schedule as
imagenet_loop, and writes the same client_<tid>.json, but *without* Orion's
interceptor (libinttemp.so) and *without* the scheduler (scheduler_eval.so).
It is therefore the reference for "normal" PyTorch inference.

The client settings are kept identical to the Orion client (single torch CPU
thread, autograd multithreading off) so that the comparison isolates the
interception + scheduling overhead. Override the CPU thread count with the
NATIVE_TORCH_THREADS environment variable if desired.

Difference in what is measured: each request ends with a busy-wait on a CUDA
event (like Orion's `block()`), instead of `torch.cuda.synchronize()`, to match
the scheduler's wait mechanism (no thread yield / wake-up latency). No
interception or scheduler is involved.
"""

import json
import os
import time

import numpy as np
import torch
from torchvision import models

NATIVE_TORCH_THREADS = int(os.environ.get("NATIVE_TORCH_THREADS", "1"))


class DummyDataLoader:
    def __init__(self, batchsize):
        self.batchsize = batchsize
        self.data = torch.rand([self.batchsize, 3, 224, 224], pin_memory=True)
        self.target = torch.ones([self.batchsize], pin_memory=True, dtype=torch.long)

    def __iter__(self):
        return self

    def __next__(self):
        return self.data, self.target


def _seed_everything(seed=42):
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def native_loop(model_name, batchsize, train, num_iters, rps, uniform,
                dummy_data, local_rank, tid, input_file='', **_ignored):
    """Run one client in plain PyTorch (no Orion)."""
    _seed_everything(42)
    try:
        torch.autograd.set_multithreading_enabled(False)
    except Exception:
        pass
    torch.set_num_threads(NATIVE_TORCH_THREADS)

    if rps > 0 and input_file == '':
        if uniform:
            sleep_times = [1.0 / rps] * num_iters
        else:
            sleep_times = np.random.exponential(scale=1.0 / rps, size=num_iters)
    elif input_file != '':
        with open(input_file) as f:
            sleep_times = json.load(f)
    else:
        sleep_times = [0] * num_iters

    print(f"SIZE is {len(sleep_times)}")

    model = models.__dict__[model_name](num_classes=1000).to(local_rank)
    loader = DummyDataLoader(batchsize)
    train_iter = enumerate(loader)
    batch_idx, batch = next(train_iter)
    gpu_data, gpu_target = batch[0].to(local_rank), batch[1].to(local_rank)

    if train:
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        criterion = torch.nn.CrossEntropyLoss().to(local_rank)
    else:
        model.eval()

    timings = []
    start = time.time()

    # Same open-loop arrival schedule as imagenet_loop. The first 10 requests
    # are warm-up and excluded from the reported percentiles.
    next_startup = time.time()

    if train:
        while batch_idx < num_iters:
            start_iter = time.time()
            gpu_data, gpu_target = batch[0].to(local_rank), batch[1].to(local_rank)
            optimizer.zero_grad()
            output = model(gpu_data)
            loss = criterion(output, gpu_target)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            timings.append(time.time() - start_iter)
            batch_idx, batch = next(train_iter)
            if batch_idx == 10:
                start = time.time()
        total_time = time.time() - start
    else:
        with torch.no_grad():
            done_event = torch.cuda.Event()
            while batch_idx < num_iters:
                cur_time = time.time()
                if cur_time >= next_startup:
                    gpu_data = batch[0].to(local_rank)
                    output = model(gpu_data)
                    # We deliberately do not use torch.cuda.synchronize(): the other
                    # baselines from the paper (ideal/orion) finish each request with
                    # a busy-wait on a CUDA event (block() -> cudaEventQuery in a
                    # loop), not with a blocking synchronization. To keep the
                    # comparison fair, we do the same here: busy-wait on the event
                    # instead of calling synchronize.
                    done_event.record()
                    while not done_event.query():
                        pass
                    req_time = time.time() - next_startup
                    timings.append(req_time)
                    if batch_idx >= 10:
                        next_startup += sleep_times[batch_idx]
                    else:
                        next_startup = time.time()
                    batch_idx, batch = next(train_iter)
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
    if not train and len(timings) > 0:
        p50 = np.percentile(timings, 50)
        p75 = np.percentile(timings, 75)
        p95 = np.percentile(timings, 95)
        p99 = np.percentile(timings, 99)
        print(f"Client {tid} finished! p50: {p50} sec, p75: {p75} sec, p95: {p95} sec, p99: {p99} sec")
        data = {
            'p50_latency': p50 * 1000,
            'p75_latency': p75 * 1000,
            'p95_latency': p95 * 1000,
            'p99_latency': p99 * 1000,
            'throughput': (batch_idx - 10) / total_time,
        }
    else:
        data = {'throughput': (batch_idx - 10) / total_time}

    with open(f'client_{tid}.json', 'w') as f:
        json.dump(data, f)
    print("Finished! Ready to join!")
