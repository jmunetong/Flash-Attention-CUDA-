# Flash Attention CUDA Makefile
# ==============================================================================

# Compiler and flags
NVCC = nvcc
CXX = g++

# CUDA architecture (adjust based on your GPU)
# Common values: 60, 61, 70, 75, 80, 86, 89
CUDA_ARCH ?= 70

# Directories
SRC_DIR = .
BUILD_DIR = build
TEST_DIR = tests

# Source files
CUDA_SOURCES = flash_fwd_kernel.cu device_functions.cu test_wrappers.cu
HEADERS = device_functions.h utils.h

# Output library
SHARED_LIB = libflash.so

# NVCC flags
NVCC_FLAGS = -std=c++14 -O3 -Xcompiler -fPIC -shared
NVCC_FLAGS += -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH)
NVCC_FLAGS += -gencode arch=compute_$(CUDA_ARCH),code=compute_$(CUDA_ARCH)
NVCC_FLAGS += -use_fast_math
NVCC_FLAGS += -lineinfo
NVCC_FLAGS += --compiler-options '-fPIC -Wall -Wextra'

# Python test files
PYTHON_TESTS = $(TEST_DIR)/test_q1.py run_tests.py

# Default target
.PHONY: all
all: build

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Check if utils.h exists, create if missing
utils.h:
	@if [ ! -f utils.h ]; then \
		echo "Creating missing utils.h..."; \
		echo '#ifndef UTILS_H' > utils.h; \
		echo '#define UTILS_H' >> utils.h; \
		echo '' >> utils.h; \
		echo '#include <cuda_runtime.h>' >> utils.h; \
		echo '#include <iostream>' >> utils.h; \
		echo '#include <cstdlib>' >> utils.h; \
		echo '' >> utils.h; \
		echo '#define CHECK_CUDA(call) do { \' >> utils.h; \
		echo '    cudaError_t err = call; \' >> utils.h; \
		echo '    if (err != cudaSuccess) { \' >> utils.h; \
		echo '        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(err) << std::endl; \' >> utils.h; \
		echo '        exit(1); \' >> utils.h; \
		echo '    } \' >> utils.h; \
		echo '} while(0)' >> utils.h; \
		echo '' >> utils.h; \
		echo '#endif // UTILS_H' >> utils.h; \
	fi

# Build the shared library
.PHONY: build
build: $(BUILD_DIR) utils.h $(SHARED_LIB)

$(SHARED_LIB): $(CUDA_SOURCES) $(HEADERS)
	@echo "Building Flash Attention CUDA library..."
	$(NVCC) $(NVCC_FLAGS) $(CUDA_SOURCES) -o $(SHARED_LIB)
	@echo "✅ Build successful: $(SHARED_LIB)"

# Run unit tests
.PHONY: test
test: build
	@echo "Running unit tests..."
	python3 $(TEST_DIR)/test_q1.py
	@echo "✅ Unit tests passed!"

# Run full benchmark suite
.PHONY: benchmark
benchmark: build
	@echo "Running benchmark suite..."
	python3 run_tests.py
	@echo "✅ Benchmarks completed!"

# Quick test with small shapes
.PHONY: test-small
test-small: build
	@echo "Running quick test with small shapes..."
	python3 run_tests.py 2 128 32
	@echo "✅ Quick test completed!"

# Performance profiling
.PHONY: profile
profile: build
	@echo "Running performance profile..."
	nvprof python3 run_tests.py 4 1024 32

# Memory check
.PHONY: memcheck
memcheck: build
	@echo "Running memory check..."
	cuda-memcheck python3 run_tests.py 2 64 32

# Clean build artifacts
.PHONY: clean
clean:
	@echo "Cleaning build artifacts..."
	rm -f $(SHARED_LIB)
	rm -rf $(BUILD_DIR)
	rm -f *.o *.ptx
	@echo "✅ Clean completed!"

# Install dependencies (Ubuntu/Debian)
.PHONY: install-deps
install-deps:
	@echo "Installing dependencies..."
	sudo apt-get update
	sudo apt-get install -y python3-pip build-essential
	pip3 install torch torchvision numpy
	@echo "✅ Dependencies installed!"

# Check CUDA installation
.PHONY: check-cuda
check-cuda:
	@echo "Checking CUDA installation..."
	@which nvcc > /dev/null || (echo "❌ CUDA not found! Install CUDA toolkit." && exit 1)
	@nvcc --version
	@nvidia-smi
	@echo "✅ CUDA check passed!"

# Check Python dependencies
.PHONY: check-python
check-python:
	@echo "Checking Python dependencies..."
	@python3 -c "import torch; print(f'PyTorch: {torch.__version__}')" || (echo "❌ PyTorch not found!" && exit 1)
	@python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
	@python3 -c "import numpy; print(f'NumPy: {numpy.__version__}')" || (echo "❌ NumPy not found!" && exit 1)
	@echo "✅ Python dependencies check passed!"

# Full system check
.PHONY: check-system
check-system: check-cuda check-python
	@echo "✅ System check completed!"

# Docker build
.PHONY: docker-build
docker-build:
	@echo "Building Docker image..."
	docker build -t flash-attention-cuda .
	@echo "✅ Docker image built!"

# Docker run
.PHONY: docker-run
docker-run:
	@echo "Running Docker container..."
	docker run --gpus all -it --rm -v $(PWD):/workspace flash-attention-cuda

# Help target
.PHONY: help
help:
	@echo "Flash Attention CUDA Makefile"
	@echo "============================="
	@echo ""
	@echo "Available targets:"
	@echo "  build          - Build the shared library (default)"
	@echo "  test           - Run unit tests"
	@echo "  benchmark      - Run full benchmark suite"
	@echo "  test-small     - Quick test with small shapes"
	@echo "  profile        - Run performance profiling with nvprof"
	@echo "  memcheck       - Run memory check with cuda-memcheck"
	@echo "  clean          - Remove build artifacts"
	@echo "  install-deps   - Install system dependencies"
	@echo "  check-system   - Check CUDA and Python setup"
	@echo "  docker-build   - Build Docker image"
	@echo "  docker-run     - Run Docker container"
	@echo "  help           - Show this help message"
	@echo ""
	@echo "Variables:"
	@echo "  CUDA_ARCH      - CUDA architecture (default: 70)"
	@echo ""
	@echo "Examples:"
	@echo "  make build CUDA_ARCH=80    # Build for RTX 30xx series"
	@echo "  make test                  # Run all tests"
	@echo "  make benchmark            # Run performance benchmarks"