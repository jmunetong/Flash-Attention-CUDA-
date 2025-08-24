FROM nvidia/cuda:11.8-devel-ubuntu20.04

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create a symbolic link for python
RUN ln -s /usr/bin/python3 /usr/bin/python

# Install Python dependencies
RUN pip3 install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install additional Python packages
RUN pip3 install numpy

# Set working directory
WORKDIR /workspace

# Copy project files
COPY . .

# Create utils.h if it doesn't exist
RUN echo '#ifndef UTILS_H\n#define UTILS_H\n\n#include <cuda_runtime.h>\n#include <iostream>\n#include <cstdlib>\n\n#define CHECK_CUDA(call) do { \\\n    cudaError_t err = call; \\\n    if (err != cudaSuccess) { \\\n        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(err) << std::endl; \\\n        exit(1); \\\n    } \\\n} while(0)\n\n#endif // UTILS_H' > utils.h

# Set CUDA architecture (adjust based on your GPU)
ENV CUDA_ARCH=70

# Build the project
RUN make clean && make build

# Set default command
CMD ["bash"]

# Expose any ports if needed (none required for this project)
# EXPOSE 8000

# Health check to verify CUDA is working
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD nvidia-smi || exit 1