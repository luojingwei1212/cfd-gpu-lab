import time
import torch

def solve_heat2d(n: int, steps: int, device: torch.device, r: float = 0.20):
    # 在指定设备（CPU 或 GPU）上直接创建二维温度场矩阵
    T = torch.zeros((n, n), dtype=torch.float32, device=device)
    T_next = torch.zeros_like(T)

    # 边界条件：顶边恒温 100°C，其余三边 0°C
    T[0, :] = 100.0
    T_next[0, :] = 100.0

    # 【关键知识点】如果是 GPU，先热身 10 步，排除首次启动 CUDA 的额外开销
    if device.type == "cuda":
        for _ in range(10):
            T_next[1:-1, 1:-1] = T[1:-1, 1:-1] + r * (
                T[2:, 1:-1] + T[:-2, 1:-1] + T[1:-1, 2:] + T[1:-1, :-2] - 4.0 * T[1:-1, 1:-1]
            )
            T, T_next = T_next, T
        # 重置初始条件再正式计时
        T.zero_(); T[0, :] = 100.0
        T_next.zero_(); T_next[0, :] = 100.0
        torch.cuda.synchronize()  # 等待 GPU 把热身任务真正全部算完

    t0 = time.perf_counter()

    for _ in range(steps):
        # 向量化五点差分：一次性更新所有内部网格点，绝不写 Python 双层 for 循环！
        T_next[1:-1, 1:-1] = T[1:-1, 1:-1] + r * (
            T[2:, 1:-1] + T[:-2, 1:-1] + T[1:-1, 2:] + T[1:-1, :-2] - 4.0 * T[1:-1, 1:-1]
        )
        T, T_next = T_next, T  # 交换缓冲，避免每步反复申请内存

    # 【关键知识点】GPU 是异步执行的！不加 synchronize() 测出来的只是“发指令时间”，不是“算完时间”
    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0
    return T, elapsed

def main():
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 是否可用: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 GPU，请检查 docker 的 --gpus all 参数！")

    print(f"当前显卡: {torch.cuda.get_device_name(0)}\n")
    print(f"{'网格规模':<14} {'步数':<6} {'CPU耗时(s)':<12} {'GPU耗时(s)':<12} {'加速比':<10} {'最大误差(°C)'}")
    print("-" * 72)

    cpu_dev = torch.device("cpu")
    gpu_dev = torch.device("cuda:0")

    # 从小网格到大网格依次对比，观察规模越大 GPU 优势越明显
    for n, steps in [(256, 300), (512, 300), (1024, 200), (2048, 100)]:
        T_cpu, t_cpu = solve_heat2d(n, steps, cpu_dev)
        T_gpu, t_gpu = solve_heat2d(n, steps, gpu_dev)

        # 把 GPU 结果搬回 CPU，和 CPU 结果逐点算最大绝对误差
        max_err = (T_cpu - T_gpu.cpu()).abs().max().item()
        speedup = t_cpu / t_gpu
        print(f"{n}x{n:<9} {steps:<6} {t_cpu:<12.4f} {t_gpu:<12.4f} {speedup:<9.1f}x {max_err:.2e}")

if __name__ == "__main__":
    main()
