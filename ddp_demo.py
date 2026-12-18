import os
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

def setup(rank: int, world_size: int):
    # 主进程通信地址与端口（多机时改为 0 号机 IP）
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    # 单卡笔记本演示用 gloo 后端；上多卡 GPU 服务器只需改为 backend="nccl"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def train_worker(rank: int, world_size: int):
    setup(rank, world_size)
    torch.manual_seed(42)

    # 造一个公开的模拟二维坐标 -> 温度场拟合任务 (T = sin(pi*x)*exp(-y))
    x = torch.rand(256, 2)
    y = torch.sin(torch.pi * x[:, 0:1]) * torch.exp(-x[:, 1:2])
    dataset = TensorDataset(x, y)

    # 【面试必问】DistributedSampler 把数据集均匀切分给不同进程，避免重复训练
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=32, sampler=sampler)

    model = nn.Sequential(
        nn.Linear(2, 16),
        nn.Tanh(),
        nn.Linear(16, 1),
    )
    # DDP 封装：反向传播时自动通过 Ring All-Reduce 同步各进程的梯度
    ddp_model = DDP(model)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=1e-2)

    for epoch in range(2):
        # 【面试必问】每个 epoch 必须调 set_epoch，否则每轮数据打乱顺序完全一样
        sampler.set_epoch(epoch)
        total_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            pred = ddp_model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        print(f"[Rank {rank}/{world_size}] Epoch {epoch+1} | Avg Loss = {avg_loss:.6f}")

    cleanup()

if __name__ == "__main__":
    world_size = 2  # 启动 2 个独立进程模拟 2 张卡并行训练
    print(f"启动 PyTorch DDP 最小验证（world_size={world_size}, backend=gloo）...")
    mp.spawn(train_worker, args=(world_size,), nprocs=world_size, join=True)
    print("DDP 多进程同步训练验证完成！")
