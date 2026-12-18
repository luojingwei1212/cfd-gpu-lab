FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

WORKDIR /workspace
COPY heat2d_bench.py ddp_demo.py ./

CMD ["python", "heat2d_bench.py"]
