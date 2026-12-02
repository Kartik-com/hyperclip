# HyperClip Self-Hosted Container - NVIDIA CUDA 12 + NVENC Acceleration
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

LABEL maintainer="HyperClip Engineering"
LABEL description="Self-hosted production AI video clipping and facial tracking engine"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,video,utility

# Install system runtime libraries, Python 3.11, and FFmpeg with hardware codec libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    curl \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-distutils \
    python3-pip \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY requirements.txt .
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install -r requirements.txt

# Copy source code and static assets
COPY src/ ./src/
COPY web/ ./web/
COPY assets/ ./assets/
COPY studio.py .
COPY run.py .

# Create input, output, and model cache directories
RUN mkdir -p /app/input /app/output /app/models

EXPOSE 8484

# Health check endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8484/api/status || exit 1

CMD ["python3", "studio.py"]
