# Orion

Orion is a fine-grained scheduler for interference-free GPU sharing across ML workloads. It is based on our EuroSys'24 paper "Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications".
**If you are looking for the artifact for the EuroSys'24 paper, please go to the 'cuda1011_version' branch**

## Table of Contents
- [Introduction](#introduction)
- [Example](#example)
- [Project Structure](#project-structure)
- [Jetson Orin Nano reproduction](#jetson-orin-nano-reproduction)
- [Hardware Requirement](#hardware-requirement)
- [Hardware Configuration used in the paper](#hardware-configuration-used-in-the-paper)
- [Installation](#installation)
- [Debugging](#debugging)
- [Paper](#paper)

## Introduction

Orion is a fine-grained, interference-free scheduler for GPU sharing across ML workloads. We assume one of the clients is high-priority, while the rest of the clients are best-effort.

Orion intercepts CUDA, CUDNN, and CUBLAS calls and submits them into software queues.
The _Scheduler_ polls these queues and schedules operations based on their resource requirements and their priority. See [ARCHITECTURE](ARCHITECTURE.md) for more details on the system and the scheduling policy.

Orion expects that each submitted job has a file where all of its operations, along with their profiles and Straming Multiprocessor (SM) requirements are listed. See [PROFILE](PROFILE.md) for detailed instructions on how to profile a client applications, and how to generate the profile files.

## Project Structure
```
> tree .
├── profiling                     # Scripts and instructions for profiling
│   ├── benchmarks                # Scripts of DNN models for profiling
│   ├── postprocessing            # Scripts for processing of profile files
└── src                           # Source code
│   ├── cuda_capture              # Code to intercept CUDA/CUDNN/CUBLAS calls
│   └── scheduler                 # Implementation of the scheduling policy
│   └── scheduler_frontend.py     # Python interface for the Orion scheduler
└── benchmarking                  # Scripts and configuration files for benchmarking
|   ├── benchmark_suite           # Training and inference scripts
|   ├── model_kernels             # Files containing profile information for the submitted models
└── related                       # Some of the related baselines: MPS, Streams, Tick-Tock
└── artifact_evaluation           # Scripts and instructions for artifact evaluation
|   ├── example                   # Basic example to test Orion functionality
|   ├── fig7                      # Scripts to reproduce Figure 7 of the paper
|   ├── fig10                     # Scripts to reproduce Figure 10 of the paper
└── setup                         # Instructions and scripts to install Orion's prerequisites.
```

## Jetson Orin Nano reproduction

This fork adds scripts to reproduce Figures 11–13 and to sweep request rates on
an NVIDIA Jetson Orin Nano (8 SMs). See `RUN_ON_JETSON.md` for full instructions
and `JETSON_REPORT.md` for the results.

| Script | Purpose |
|--------|---------|
| `jetson/run_experiments.py` | Runs the Figure 11/12/13 matrix (all baselines, p50/p75/p95/p99) |
| `jetson/gather_results.py`  | Aggregates per-run results into per-percentile summaries |
| `jetson/plot_figures.py`    | Plots per-figure `p{50,75,95,99}.png` |
| `jetson/run_rps_sweep.py`   | RPS sweep: p99 latency vs request rate / load for every baseline |

```bash
python3 jetson/run_experiments.py      # full matrix
python3 jetson/gather_results.py       # summaries + CSVs
python3 jetson/plot_figures.py         # per-figure plots
python3 jetson/run_rps_sweep.py        # latency-vs-RPS sweep (plots built-in)
```

### RPS sweep modes

`jetson/run_rps_sweep.py` sweeps the request rate on the x-axis and plots HP
p99 (and p50/p75/p95) on the y-axis. It has three modes, one per experiment
shape, each writing to its own results/plots directory:

| `--mode` | Experiment shape | x-axis | Baselines |
|----------|------------------|--------|-----------|
| `poisson` (default) | Fig-12 style: HP + 1 BE (or solo HP) | per-client rate (HP & BE at same rate = 2× total) | Native, Ideal, Orion, Streams, MPS, REEF, Temporal |
| `apollo` | Fig-11 style: HP follows the Apollo trace | trace speedup (× original rate) | Native, Ideal, Orion, Streams, MPS, REEF, Temporal |
| `multi_be` | Fig-13 style: 1 HP + 4 BE | per-BE rate (all 4 BE share it) | Orion, MPS, REEF |

```bash
python3 jetson/run_rps_sweep.py                    # poisson (total load)
python3 jetson/run_rps_sweep.py --mode apollo      # Apollo trace scaling
python3 jetson/run_rps_sweep.py --mode multi_be    # 5-client background load
python3 jetson/run_rps_sweep.py --mode apollo --smoke   # quick test (any mode)
```

In `poisson` and `apollo`, `Native`/`Ideal` are solo (one HP client, no BE) and
serve as the plain-PyTorch / harness references; the other baselines add a
best-effort client. In `multi_be` only the collocation baselines are swept
(`Native`/`Ideal` have no BE to vary).

## Hardware Requirements
Orion currently supports NVIDIA GPUs.

## Hardware Configuration
The current version of Orion has been tested on NVIDIA H100 and RTX-3090, with CUDA 12.6.

For the experiments presented in the paper, we evaluated Orion in Google Cloud Platform VMs with the following configurations:
* n1-standard-8 VM (8 vCPUs, 30GB of DRAM) with an V100-16GB GPU, with CUDA 10.2
* a2-highgpu-1g VM (12 vCPUs, 85GB of DRAM) with an A100-40GB GPU, with CUDA 11.3
In both cases, the machines have Ubuntu 18.04.

## Installation
see [INSTALL](INSTALL.md).

## Debugging
see [DEBUGGING](DEBUGGING.md).

## Example

See [PROFILE](PROFILE.md) to generate profiling files for each workload.
Create a json file containing all the info for the workloads that are about to share the GPU. See examples under 'artifact_evaluation/example'.

The file 'launch_jobs.py' is responsible for spawning the scheduler and the application thread(s). Orion uses *LD_PRELOAD* to overwrite calls in CUDA runtime, CUDNN and CUBLAS.
This is an example of running the 'launch_jobs.py' script with only one client using a config found [here](benchmarking/config.json):

```bash
LD_PRELOAD=/root/orion/src/cuda_capture/libinttemp.so:/usr/local/lib/python3.10/dist-packages/torch/lib/../../nvidia/cudnn/lib/libcudnn.so.9:/usr/local/lib/python3.10/dist-packages/torch/lib/../../nvidia/cublas/lib/libcublasLt.so.12:/usr/local/lib/python3.10/dist-packages/torch/lib/../../nvidia/cublas/lib/libcublas.so.12 python3 benchmarking/launch_jobs.py --algo orion --config_file benchmarking/config.json
```


## Paper
If you use Orion, please cite our paper:
```bibtex
@inproceedings{eurosys24orion,
  author = {Strati, Foteini and Ma, Xianzhe and Klimovic, Ana},
  title = {Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications},
  year = {2024},
  isbn = {9798400704376},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3627703.3629578},
  doi = {10.1145/3627703.3629578},
  booktitle = {Proceedings of the Nineteenth European Conference on Computer Systems},
  pages = {1075–1092},
  numpages = {18},
  keywords = {GPUs, Machine Learning},
  location = {Athens, Greece},
  series = {EuroSys '24}
}
```
