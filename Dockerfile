FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

WORKDIR /workspace
COPY requirements.txt ./
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

COPY heat2d_bench.py ddp_demo.py pinn_heat2d.py ./

CMD ["python", "heat2d_bench.py"]
