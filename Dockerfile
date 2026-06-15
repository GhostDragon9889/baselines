FROM nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    CODE_DIR=/root/code \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        ffmpeg \
        cmake \
        libopenmpi-dev \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY . $CODE_DIR/baselines
WORKDIR $CODE_DIR/baselines

RUN rm -rf __pycache__ \
    && find . -name "*.pyc" -delete \
    && python3 -m pip install --break-system-packages -U pip setuptools wheel \
    && python3 -m pip install --break-system-packages -r requirements-cu129.txt \
    && python3 -m pip install --break-system-packages -e .[test]

CMD ["/bin/bash"]
