// test_wrappers.cu
//
// Tiny kernels that call the device functions so that
// Python can test them individually.
//
// ---------------------------------------------------------------------
#include <cuda.h>
#include <cuda_runtime.h>

#include "device_functions.h"  // declares the three device functions

// ----------------------------- constants ------------------------------
constexpr int ROWS = 128;
constexpr int COLS = 32;
constexpr int D = 32;

// ----------------------------- wrappers -------------------------------
template <int ROWS, int COLS>
__global__ void kernel_load_g2s(const float* __restrict__ g,
                                float* __restrict__ out,
                                int g_rows,
                                int g_stride) {
  __shared__ float sm[ROWS][COLS];
  float* tile = &sm[0][0];  // ROWS×COLS floats
  load_g2s<ROWS, COLS>(g, g_stride, tile, COLS, g_rows);

  // copy the full shared tile back to global for host inspection
  int idx = threadIdx.x + blockDim.x * threadIdx.y;
  for (int k = idx; k < ROWS * COLS; k += blockDim.x * gridDim.x)
    out[k] = tile[k];
}

__global__ void kernel_qk_row(const float* __restrict__ q,       // [D]
                              const float* __restrict__ k_tile,  // [COLS*D]
                              float* __restrict__ out)           // [COLS]
{
  __shared__ float qtile[D];     // one Q row
  __shared__ float kt[COLS][D];  // full K-tile
  float scores[COLS];

  int tid = threadIdx.x;  // 0..127

  // 1) load full Q row into shared
  for (int i = tid; i < D; i += blockDim.x) {
    qtile[i] = q[i];
  }
  __syncthreads();

  // 2) cooperatively load K_tile (COLS*D floats)
  int total = COLS * D;
  for (int idx = tid; idx < total; idx += blockDim.x) {
    int r = idx / D;  // K tile row
    int c = idx % D;  // K tile col
    kt[r][c] = k_tile[idx];
  }
  __syncthreads();

  // 3) call the templated device function
  qk_row<COLS, D>(qtile, kt, scores);
  __syncthreads();

  // 4) write back only the first COLS lanes
  if (tid < COLS) {
    out[tid] = scores[tid];
  }
}

__global__ void kernel_softmax(float* __restrict__ scores,
                               float* __restrict__ stats,  // 2-element out
                               int row_idx,
                               int col0,
                               int S,
                               bool causal) {
  float m, l;
  row_softmax<COLS>(scores, row_idx, col0, S, causal, m, l);
  stats[0] = m;
  stats[1] = l;
}
// ----------------------------- C exports ------------------------------
extern "C" {

void test_load_g2s(const float* d_in,
                   float* d_out,
                   int valid_rows,
                   int g_stride,
                   cudaStream_t s) {
  dim3 block(128);
  kernel_load_g2s<ROWS, COLS><<<1, block, ROWS * COLS * sizeof(float), s>>>(
      d_in, d_out, valid_rows, g_stride);
}

void test_qk_row(const float* d_q,
                 const float* d_k,
                 float* d_out,
                 cudaStream_t s) {
  kernel_qk_row<<<1, 128, 0, s>>>(d_q, d_k, d_out);
}

void test_row_softmax(float* d_scores,
                      float* d_stats,
                      int row_idx,
                      int col0,
                      int S,
                      bool causal,
                      cudaStream_t s) {
  kernel_softmax<<<1, 1, 0, s>>>(d_scores, d_stats, row_idx, col0, S, causal);
}
}  // extern "C"
