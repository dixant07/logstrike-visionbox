# =============================================================================
# VisionBox AI Platform - Docker Configuration
# =============================================================================
# 
# Multi-stage build for edge (Jetson) and cloud deployments
#
# Build for edge (Jetson):
#   docker build --target edge -t visionbox:edge .
#
# Build for cloud:
#   docker build --target cloud -t visionbox:cloud .
#
# =============================================================================

# -----------------------------------------------------------------------------
# Base Stage - Common dependencies
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY pyproject.toml README.md ./
COPY src ./src

# Install base dependencies
RUN pip install --no-cache-dir -e .

# -----------------------------------------------------------------------------
# Edge Stage - Jetson/TensorRT optimized
# -----------------------------------------------------------------------------
FROM nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3 AS edge-base

WORKDIR /app

# Install Python dependencies
RUN pip3 install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    sqlalchemy \
    pydantic \
    pydantic-settings \
    redis \
    python-multipart \
    structlog \
    pyyaml

# Copy application
COPY src ./src
COPY pyproject.toml README.md ./

# Install the application
RUN pip3 install --no-cache-dir -e .

# Create directories
RUN mkdir -p /app/data /app/config /app/models

# Environment
ENV PYTHONUNBUFFERED=1
ENV DEPLOYMENT_MODE=edge_first
ENV DB_URL=sqlite:////app/data/visionbox.db

EXPOSE 8000

ENTRYPOINT ["python3", "-m", "visionbox.cli", "serve"]

# -----------------------------------------------------------------------------
# Cloud Stage - GPU server optimized
# -----------------------------------------------------------------------------
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 AS cloud-base

WORKDIR /app

# Install Python and dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3-pip \
    python3.11-venv \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN ln -sf /usr/bin/python3.11 /usr/bin/python3 && \
    ln -sf /usr/bin/python3 /usr/bin/python

# Copy and install
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip3 install --no-cache-dir -e ".[cloud,async-db]"

# Create directories
RUN mkdir -p /app/data /app/config /app/models

# Environment
ENV PYTHONUNBUFFERED=1
ENV DEPLOYMENT_MODE=cloud_first

EXPOSE 8000

ENTRYPOINT ["python3", "-m", "visionbox.cli", "serve", "--workers", "4"]

# -----------------------------------------------------------------------------
# Development Stage
# -----------------------------------------------------------------------------
FROM base AS development

RUN pip install --no-cache-dir -e ".[dev]"

ENV PYTHONUNBUFFERED=1
ENV DEBUG=true

EXPOSE 8000

CMD ["uvicorn", "visionbox.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# -----------------------------------------------------------------------------
# Final Targets
# -----------------------------------------------------------------------------
FROM edge-base AS edge
FROM cloud-base AS cloud
FROM development AS dev
