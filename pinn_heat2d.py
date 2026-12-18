import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")  # 容器内无图形界面，必须用 Agg 后端保存图片
import matplotlib.pyplot as plt

def solve_fdm_steady(n: int = 65, iters: int = 6000, device: str = "cpu"):
    # 归一化温度场 [0, 1]：顶边(y=1)为 1.0(100°C)，其余三边为 0.0(0°C)
    T = torch.zeros((n, n), dtype=torch.float32, device=device)
    T[-1, :] = 1.0
    T_new = T.clone()
    t0 = time.perf_counter()
    for _ in range(iters):
        # Jacobi 五点差分迭代求解稳态 Laplace 方程 T_xx + T_yy = 0
        T_new[1:-1, 1:-1] = 0.25 * (
            T[2:, 1:-1] + T[:-2, 1:-1] + T[1:-1, 2:] + T[1:-1, :-2]
        )
        T, T_new = T_new, T
    elapsed = time.perf_counter() - t0
    return (T.cpu().numpy() * 100.0), elapsed

class MLP(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, xy):
        return self.net(xy)

def pde_residual(model: nn.Module, xy: torch.Tensor):
    # 【面试必问】PINN 核心：利用 PyTorch 自动微分(autograd)求二阶空间偏导
    T = model(xy)
    grads = torch.autograd.grad(
        T, xy, grad_outputs=torch.ones_like(T), create_graph=True
    )[0]
    T_x, T_y = grads[:, 0:1], grads[:, 1:2]
    T_xx = torch.autograd.grad(
        T_x, xy, grad_outputs=torch.ones_like(T_x), create_graph=True
    )[0][:, 0:1]
    T_yy = torch.autograd.grad(
        T_y, xy, grad_outputs=torch.ones_like(T_y), create_graph=True
    )[0][:, 1:2]
    return T_xx + T_yy

def main():
    os.makedirs("results", exist_ok=True)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # 1) 先算传统有限差分参考解（65x65 网格）
    n = 65
    T_fdm, t_fdm = solve_fdm_steady(n=n, iters=6000, device="cpu")
    print(f"[FDM 基准] 65x65, 6000 iters | 耗时: {t_fdm:.3f} s")

    # 2) 构建 PINN 训练集：内部物理配点 + 四条边界点
    n_col = 2048
    n_bc = 160
    xs_bc = torch.linspace(0.0, 1.0, n_bc, device=device).unsqueeze(1)
    zeros = torch.zeros_like(xs_bc)
    ones = torch.ones_like(xs_bc)

    # 边界：上边 T=1，下/左/右 T=0
    xy_bc = torch.cat([
        torch.cat([xs_bc, ones], dim=1),   # top
        torch.cat([xs_bc, zeros], dim=1),  # bottom
        torch.cat([zeros, xs_bc], dim=1),  # left
        torch.cat([ones, xs_bc], dim=1),   # right
    ], dim=0)
    T_bc_target = torch.cat([ones, zeros, zeros, zeros], dim=0)

    model = MLP(hidden=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    epochs = 2000
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        optimizer.zero_grad()
        # 每步采样内部点（避免死背固定网格）
        xy_col = torch.rand((n_col, 2), device=device, requires_grad=True)
        res = pde_residual(model, xy_col)
        loss_pde = torch.mean(res ** 2)
        loss_bc = torch.mean((model(xy_bc) - T_bc_target) ** 2)
        loss = loss_pde + 20.0 * loss_bc
        loss.backward()
        optimizer.step()
        if ep in (1, 500, 1000, 1500, 2000):
            print(f"[PINN] Epoch {ep:4d}/{epochs} | PDE={loss_pde.item():.2e} | BC={loss_bc.item():.2e}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_train = time.perf_counter() - t0

    # 3) PINN 推理整张 65x65 网格（只做一次前向传播，毫秒级）
    grid_1d = torch.linspace(0.0, 1.0, n, device=device)
    Y, X = torch.meshgrid(grid_1d, grid_1d, indexing="ij")
    xy_eval = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)

    with torch.no_grad():
        t_inf0 = time.perf_counter()
        T_pinn = (model(xy_eval).reshape(n, n) * 100.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf = time.perf_counter() - t_inf0
        T_pinn = T_pinn.cpu().numpy()

    # 4) 计算相对 L2 误差与绝对误差（排除两上角点奇异性另作说明）
    abs_err = np.abs(T_pinn - T_fdm)
    rel_l2 = np.linalg.norm(T_pinn - T_fdm) / np.linalg.norm(T_fdm)
    max_err = abs_err.max()
    mean_err = abs_err.mean()
    print(f"\n[对比结果] PINN 训练耗时: {t_train:.2f} s | 单次推理耗时: {t_inf*1000:.2f} ms")
    print(f"[精度验证] 相对 L2 误差: {rel_l2*100:.2f}% | 平均绝对误差: {mean_err:.2f} °C | 最大误差(含角点奇异): {max_err:.2f} °C")

    # 5) 画出 2x2 综合工程图（前三张为物理场对比，第四张为 heat2d_bench.py 实测加速比）
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), dpi=150)
    extent = [0, 1, 0, 1]

    im0 = axes[0, 0].imshow(T_fdm, origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=100)
    axes[0, 0].set_title("FDM Reference (65x65, 6000 iters)")
    axes[0, 0].set_xlabel("x"); axes[0, 0].set_ylabel("y")
    plt.colorbar(im0, ax=axes[0, 0], label="T (°C)")

    im1 = axes[0, 1].imshow(T_pinn, origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=100)
    axes[0, 1].set_title(f"PINN Prediction (Rel L2 = {rel_l2*100:.2f}%)")
    axes[0, 1].set_xlabel("x"); axes[0, 1].set_ylabel("y")
    plt.colorbar(im1, ax=axes[0, 1], label="T (°C)")

    im2 = axes[1, 0].imshow(abs_err, origin="lower", extent=extent, cmap="viridis")
    axes[1, 0].set_title(f"Absolute Error |PINN - FDM| (MAE = {mean_err:.2f} °C)")
    axes[1, 0].set_xlabel("x"); axes[1, 0].set_ylabel("y")
    plt.colorbar(im2, ax=axes[1, 0], label="|ΔT| (°C)")

    # 使用 heat2d_bench.py 在本机 RTX 3060 上的实测加速比
    grids = ["256²", "512²", "1024²", "2048²"]
    speedups = [0.6, 2.5, 14.0, 18.9]
    bars = axes[1, 1].bar(grids, speedups, color=["#94a3b8", "#60a5fa", "#2563eb", "#1d4ed8"], width=0.58)
    axes[1, 1].axhline(1.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Break-even (1.0x)")
    axes[1, 1].set_title("2D Transient Heat: RTX 3060 GPU Speedup vs CPU")
    axes[1, 1].set_ylabel("Speedup (CPU / GPU)")
    axes[1, 1].set_xlabel("Grid Size")
    axes[1, 1].set_ylim(0, 22.5)
    axes[1, 1].legend(loc="upper left")
    for b, v in zip(bars, speedups):
        axes[1, 1].text(b.get_x() + b.get_width()/2, v + 0.45, f"{v:.1f}x", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    out_path = "results/cfd_gpu_pinn_summary.png"
    plt.savefig(out_path, dpi=150)
    print(f"已保存汇总图表: {out_path}")

if __name__ == "__main__":
    main()
