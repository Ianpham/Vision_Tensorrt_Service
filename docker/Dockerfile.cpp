# docker/Dockerfile.cpp
FROM nvcr.io/nvidia/tensorrt:23.08-py3 as builder

WORKDIR /workspace

# Install build dependencies
RUN apt-get update && apt-get install -y \
    cmake \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install pybind11
RUN pip install pybind11[global]

# Copy source code
COPY . .

# Set environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV TENSORRT_HOME=/usr/local/tensorrt

# Build C++ extensions
RUN chmod +x scripts/build_cpp.sh && ./scripts/build_cpp.sh

# Build Python package
RUN pip install -e .

# Runtime stage
FROM nvcr.io/nvidia/tensorrt:23.08-py3-runtime

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy built application from builder
COPY --from=builder /workspace /app
COPY --from=builder /opt/conda/lib/python3.10/site-packages/vision_tensorrt_cpp* /opt/conda/lib/python3.10/site-packages/

# Create models directory
RUN mkdir -p /app/models

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8080/health || exit 1

# Run application
CMD ["python", "-m", "uvicorn", "src.api.hybrid_handlers:app", "--host", "0.0.0.0", "--port", "8080"]