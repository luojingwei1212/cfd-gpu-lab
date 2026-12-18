# CFD Thermal GPU Acceleration, Docker Deployment & PINN Benchmark

Public 2D heat conduction benchmark comparing CPU vs GPU acceleration, Docker containerization, PyTorch DDP minimal workflow, and PINN vs FDM trade-offs (100% open benchmark, no restricted data).

[results/cfd_gpu_pinn_summary.png]

## Environment
- WSL2 (Ubuntu) + Docker Desktop
- NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)
- Base image: `pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime` (CUDA 12.4)

## 1. 2D Transient Heat Conduction: CPU vs GPU (`heat2d_bench.py`)
Explicit 5-point finite difference (`r = 0.20`, `float32`, warmup + `torch.cuda.synchronize()`):

| Grid | Steps | CPU (s) | GPU (s) | Speedup | Max Abs Error (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 256x256 | 300 | 0.0471 | 0.0765 | 0.6x | 0.00e+00 |
| 512x512 | 300 | 0.2218 | 0.0884 | 2.5x | 0.00e+00 |
| 1024x1024 | 200 | 1.1453 | 0.0820 | 14.0x | 0.00e+00 |
| 2048x2048 | 100 | 2.3386 | 0.1239 | **18.9x** | **0.00e+00** |

## 2. 2D Steady Laplace Conduction: PINN vs FDM (`pinn_heat2d.py`)
- FDM reference (`65x65`, 6000 Jacobi iters): **0.211 s**
- PINN (`MLP [2-64-64-64-1]`, 2000 Adam epochs on RTX 3060): train **18.42 s**, single-pass inference **1.43 ms**
- Accuracy vs FDM: **MAE = 1.12 °C**, **Relative L2 = 7.85%**, max error = **50.28 °C** (located at the top-corner Dirichlet discontinuity where 100 °C meets 0 °C)
- Engineering takeaway: for a single solve FDM is faster; PINN's millisecond inference pays off in multi-query / parametric sweeps.

## 3. PyTorch DDP Minimal Template (`ddp_demo.py`)
- Validated 2-process `gloo` backend (`init_process_group`, `DistributedSampler`, `set_epoch`, gradient sync); Epoch 1→2 Avg Loss converged from ~0.45 to ~0.12.
- Ready to switch to `backend="nccl"` on multi-GPU servers.

## Quick Start

    docker build -t cfd-gpu-lab:v2 .
    docker run --rm --gpus all cfd-gpu-lab:v2 python heat2d_bench.py
    docker run --rm cfd-gpu-lab:v2 python ddp_demo.py
    docker run --rm --gpus all -v "$(pwd)/results":/workspace/results cfd-gpu-lab:v2 python pinn_heat2d.py
