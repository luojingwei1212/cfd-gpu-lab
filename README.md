# CFD Thermal GPU Acceleration & Containerized Deployment Lab

Public 2D transient heat conduction benchmark with PyTorch GPU acceleration, Dockerfile packaging, and a PyTorch DDP minimal template.

## Environment
- WSL2 (Ubuntu) + Docker Desktop
- NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)
- Base image: pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

## 2D Heat Conduction Benchmark (heat2d_bench.py)
Explicit 5-point finite difference (r = 0.20, float32, warmup + torch.cuda.synchronize()):

| Grid | Steps | CPU (s) | GPU (s) | Speedup | Max Abs Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 256x256 | 300 | 0.0471 | 0.0765 | 0.6x | 0.00e+00 |
| 512x512 | 300 | 0.2218 | 0.0884 | 2.5x | 0.00e+00 |
| 1024x1024 | 200 | 1.1453 | 0.0820 | 14.0x | 0.00e+00 |
| 2048x2048 | 100 | 2.3386 | 0.1239 | 18.9x | 0.00e+00 |

## Quick Start

    docker build -t cfd-gpu-lab:v1 .
    docker run --rm --gpus all cfd-gpu-lab:v1
    docker run --rm cfd-gpu-lab:v1 python ddp_demo.py
