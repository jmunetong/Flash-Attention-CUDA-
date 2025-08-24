// add include guard
#ifndef DEVICE_FUNCTIONS
#define DEVICE_FUNCTIONS

#include <cuda.h>
#include <cuda_runtime.h>
#include "device_functions.h"
#include "utils.h"

/*============================================================================
 * 1. Generic global→shared tile loader                                      *
 *===========================================================================*/
/**
 * Cooperative copy of a ROWS×COLS tile from global to shared memory.

 Assume `g_ptr` is stored in a row-major fashion with `g_stride` columns.
 Assume `s_ptr` is stored in a row-major fashion with `s_stride` columns.

 Load `valid_rows` rows from `g_ptr` to `s_ptr`, and set the rest of the
 unused rows in `s_ptr` to zero.

 Assume threads are organized in a 1-D block.

 Do not assume anything about the number of threads in a block, so you should
 take care of the case when the number of threads is less than the number of
 elements to be copied.
 */
template <int ROWS, int COLS>
__device__ void load_g2s(const float* __restrict__ g_ptr,
                         int g_stride,
                         float* __restrict__ s_ptr,
                         int s_stride,
                         int valid_rows) {
  // TODO: Q 1.1
  int block_dim = blockDim.x;
  int total_elements = ROWS *COLS;


  for (int i = threadIdx.x; i < total_elements; i +=block_dim){
    int row_shared_idx = i/COLS;
    int col_shared_idx = i %COLS; // If we want to avoid bank conflict COLS should be COLS +1 but because we are using a (128 * 32) tile we can use COLS directly because we want to make sure 32 threads belong to the same warp

    if (row_shared_idx < valid_rows) {
      s_ptr[row_shared_idx * s_stride + col_shared_idx] = g_ptr[row_shared_idx * g_stride + col_shared_idx];
    } else {
      s_ptr[row_shared_idx * s_stride + col_shared_idx] = 0.0f; 
    }
    
  }

}

/*============================================================================
 * 2. Row GEMM (one row of Q × K_TILE rows of K)
 *===========================================================================*/
/**
 * Compute the scaled dot product of a
 row of Q matrix (1×D) with K_TILE rows of K
 matrix.

 The result is stored in `scores` array.

  `q_row` is a row of Q matrix (1×D).
  `kt` is a K×D tile of K/V matrix (K rows × D cols).
  `scores` is an array of K scores (1×K).

 The result should be scaled by 1/sqrt(D).

 All the computation should be done by one thread.

 Some useful tips:
  - sqrtf computes the square root of a float.

 */
template <int K_TILE, int BLOCK_D>
__device__ void qk_row(const float q_row[BLOCK_D],
                       const float kt[K_TILE][BLOCK_D],
                       float scores[K_TILE]) {
  // TODO: Q 1.2
  int thread_idx = threadIdx.x;
  int idx = thread_idx + blockDim.x * blockIdx.x;
  float sum = 0.0f;
  for (int i = idx; i < K_TILE; i += blockDim.x) {
    float dot_product = 0.0f;
    for (int j = 0; j < BLOCK_D; ++j) {
      dot_product += q_row[j] * kt[i][j];
    }
    scores[i] = dot_product / sqrtf(static_cast<float>(BLOCK_D));
    sum += dot_product;
  }

}

/*============================================================================
 * 3. Row softmax with causal option                                          *
 *===========================================================================*/
/**
 * Compute the softmax and running statistics of a row of scores.

`scores` is an array of K scores (1×K) -- this is the output of qk_row.
`q_row_idx` is the global row index of Q matrix (row of Q matrix).
`k_row_idx` is the global starting row index of the tile of K this row
 corresponds to.
`N` is the total number of rows in Q, K and V (the sequence length).

`causal` is a flag to indicate whether to use causal mask.
        If causal is true, the pre-softmax scores of all pairs (q_row, k_row) where
        k_row > q_row should be set to -1e30f.


 The result should be stored inplace in `scores` array.
 The max of the pre-softmax scores should be stored in `row_max`.
 The sum of the unnormalized, numerically stabilized softmax should be stored in
 `row_sum`. See the HW pdf for a precise description.

 All the computation should be done by one thread.

 Some useful tips:
  - `-1e30f` can be used to represent -infinity.
  - `__expf(x)` computes the exponential of x.
  - `fmaxf(a, b)` returns the maximum of a and b.
 */
template <int K_TILE>
__device__ void row_softmax(float scores[K_TILE],
                            int q_row_idx,
                            int k_row_idx,
                            int N,
                            bool causal,
                            float& m,
                            float& l) {
  // TODO: Q 1.3

  for (int j = 0; j < K_TILE; ++j) {
      if ((causal && k_row_idx + j > q_row_idx) || k_row_idx + j >= N) {
        scores[j] = -1e30f;  // Apply causal mask if causal or if we are out of our bounds
        
      }
    }

  float row_max = -1e30f;  
  for (int j = 0; j < K_TILE; ++j) {
    row_max = fmaxf(row_max, scores[j]);
  }
  m = row_max;
  l = 0.0f;
  for (int j = 0; j < K_TILE; ++j) {
    scores[j] = __expf(scores[j] - m); 
    l += scores[j];
  }
  for (int j = 0; j < K_TILE; ++j) {
    scores[j] /= l;
  }


}

// explicit instantiation of template functions
constexpr int Q_TILE = 128;  // rows per thread‑block (threads)
constexpr int K_TILE = 32;   // columns per K/V tile
constexpr int D = 32;        // embedding dim (fixed)

template __device__ void qk_row<K_TILE, D>(const float q_row[D],
                                           const float kt[K_TILE][D],
                                           float scores[K_TILE]);
template __device__ void row_softmax<K_TILE>(float scores[D],
                                             int q_row_idx,
                                             int k_row_idx,
                                             int N,
                                             bool causal,
                                             float& m,
                                             float& l);
template __device__ void load_g2s<Q_TILE, D>(const float* __restrict__ g_ptr,
                                             int g_stride,
                                             float* __restrict__ s_ptr,
                                             int s_stride,
                                             int valid_rows);

#endif
