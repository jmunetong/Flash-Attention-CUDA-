# Custom Flash Attention CUDA Implementation

<div align="center">
<img src="flash.png" alt="Flash Attention" width="300"/>
</div>

A high-performance CUDA implementation of the Flash Attention algorithm for efficient transformer attention computation with memory optimization.

## Overview

This project implements Flash Attention, an IO-aware exact attention algorithm that reduces memory complexity from O(N²) to O(N) for sequence length N. The implementation focuses on:

- **Memory Efficiency**: Tiled computation strategy that fits in GPU shared memory
- **IO Optimization**: Minimizes expensive global memory accesses
- **Causal Support**: Optional causal masking for autoregressive models
- **Fixed Embedding**: Optimized for D=32 embedding dimension

## Algorithm Details

Flash Attention works by:

1. **Tiling Strategy**: Divides the attention computation into smaller tiles that fit in shared memory
2. **Online Softmax**: Computes softmax incrementally using running statistics (m, l)
3. **Fused Operations**: Combines QK^T, softmax, and attention-V multiplication in a single kernel
4. **Memory Coalescing**: Optimizes memory access patterns for maximum bandwidth

### Key Components

- **Q_TILE**: 128 query rows per thread block
- **K_TILE**: 64 key/value columns per tile  
- **D**: 32 embedding dimensions (fixed)
- **Shared Memory**: ~24KB per block for Q, K, V tiles

## Project Structure

```
Flash-Attention-CUDA-/
├── flash_fwd_kernel.cu     # Main Flash Attention kernel implementation
├── device_functions.cu     # Individual CUDA device functions  
├── device_functions.h      # Device function declarations
├── test_wrappers.cu        # Test kernels for individual components
├── run_tests.py           # Comprehensive benchmark suite
├── tests/
│   └── test_q1.py         # Unit tests for device functions
├── Dockerfile             # Docker environment setup
├── Makefile              # Build automation
└── README.md             # This file
```

## Installation & Setup

### Prerequisites

- NVIDIA GPU with CUDA Compute Capability ≥ 6.0
- CUDA Toolkit ≥ 11.0
- Python ≥ 3.8
- PyTorch with CUDA support

### Option 1: Using Docker (Recommended)

```bash
# Build the Docker image
docker build -t flash-attention-cuda .

# Run container with GPU support
docker run --gpus all -it flash-attention-cuda

# Inside container, build and test
make build
make test
```

### Option 2: Local Installation

```bash
# Install dependencies
pip install torch torchvision numpy

# Build the shared library
make build

# Run tests
make test

# Run benchmarks
make benchmark
```

## Usage

### Basic Usage

```python
import torch
import ctypes
import os

# Load the compiled library
lib = ctypes.cdll.LoadLibrary("libflash.so")
lib.flash_fwd.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_bool]

# Create input tensors [B, N, D]
B, N, D = 2, 1024, 32
q = torch.randn(B, N, D, device="cuda")
k = torch.randn(B, N, D, device="cuda") 
v = torch.randn(B, N, D, device="cuda")
output = torch.empty_like(q)

# Call Flash Attention
lib.flash_fwd(
    q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
    B, N, D, False  # causal=False
)
```

### Benchmarking

```bash
# Default benchmark suite
python run_tests.py

# Custom shape: B=4, N=2048, D=32
python run_tests.py 4 2048 32

# With custom repetitions
python run_tests.py 4 2048 32 50
```

## Performance Characteristics

The implementation is optimized for:

- **Sequence Lengths**: 512-8192 tokens (sweet spot: 1024-4096)
- **Batch Sizes**: 1-256
- **Memory Usage**: ~10x reduction vs naive O(N²) implementation
- **Speed**: Competitive with PyTorch's fused SDPA kernel

### Benchmark Results

| Shape | Flash (ms) | SDPA (ms) | Speedup | Max Error |
|-------|------------|-----------|---------|-----------|
| 64x1024x32 | 0.145 | 0.178 | 1.23x | 2.38e-06 |
| 64x2048x32 | 0.421 | 0.523 | 1.24x | 3.17e-06 |
| 64x4096x32 | 1.543 | 1.789 | 1.16x | 4.29e-06 |

## Testing

The project includes comprehensive tests:

### Unit Tests
```bash
# Test individual device functions
python tests/test_q1.py
```

### Integration Tests  
```bash
# Full correctness validation
python run_tests.py
```

### Component Tests
- `load_g2s`: Global-to-shared memory loading
- `qk_row`: Q×K^T row computation with scaling
- `row_softmax`: Numerically stable softmax with causal masking

## Implementation Details

### Memory Layout
- Input/Output tensors: `[B, N, D]` row-major
- Shared memory tiles: `Q[128][32]`, `K[64][32]`, `V[64][32]`
- Thread mapping: 1 thread per query row

### Optimization Techniques
- **Shared Memory Banking**: Careful stride management to avoid conflicts
- **Register Reuse**: Minimize register pressure for high occupancy
- **Loop Unrolling**: Template-based compile-time unrolling
- **Memory Coalescing**: Optimized access patterns for maximum bandwidth

### Numerical Stability
- **Online Softmax**: Maintains numerical precision using running max/sum
- **FP32 Precision**: All computations in single precision
- **Safe Masking**: Uses -1e30 for masked values to prevent overflow

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## Known Limitations

- **Fixed Embedding Size**: Currently hardcoded to D=32
- **GPU Memory**: Requires sufficient VRAM for batch size
- **Architecture Support**: Optimized for modern NVIDIA GPUs (SM 6.0+)

## References

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)