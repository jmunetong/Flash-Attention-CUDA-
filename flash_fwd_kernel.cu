// flash_fwd_kernel.cu
// ----------------------------------------------------------------------------------
// Assumptions
//    Input/Output tensors are shape  [B, N, D]  (row‑major contiguous in D).
//    B is the batch dimension.
//    Embedding dimension D == 32 (D).
//    One thread per query row, Q_TILE rows per block ⇒ Q_TILE threads per
//    block.
// ----------------------------------------------------------------------------------

#include <cuda.h>
#include <cuda_runtime.h>
#include <cassert>
#include <iostream>
#include "utils.h"

namespace flash {

// ---- compile‑time tile sizes --------------------------------------------
constexpr int Q_TILE = 128;  // rows per thread‑block (threads)
constexpr int K_TILE = 64;   // columns per K/V tile
constexpr int D = 32;        // embedding dim (fixed)

/*============================================================================
 * 1. Generic global→shared tile loader                                      *
 *===========================================================================*/
template <int ROWS, int COLS>
__forceinline__ __device__ void load_g2s(const float* __restrict__ g_ptr,
                                         int g_stride,
                                         float* __restrict__ s_ptr,
                                         int s_stride,
                                         int valid_rows) {
  int block_dim = blockDim.x;
  int thread_id = threadIdx.x;
  int total_elements = ROWS * COLS;
  int row_shared_idx;
  int col_shared_idx;
                                          
  #pragma unroll
  for (int i = thread_id; i < total_elements; i += block_dim) {
    row_shared_idx = i / COLS;
    col_shared_idx = i % COLS;

    if (row_shared_idx < valid_rows && col_shared_idx < D) {
      s_ptr[row_shared_idx * s_stride + col_shared_idx] = g_ptr[row_shared_idx * g_stride + col_shared_idx];
    } else {
      s_ptr[row_shared_idx * s_stride + col_shared_idx] = 0.0f; 
    }
  }
}

/*============================================================================
 * 2. Row GEMM (Row of Q x Tile of K)
 *===========================================================================*/
__forceinline__ __device__ void qk_row(const float q_row[D],
                                       const float kt[K_TILE][D],
                                       float scores[K_TILE]) {
  // Each thread computes its query row against all K rows in the tile
  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
  float dot_product;
  #pragma unroll
  for (int k = 0; k < K_TILE; k++) {
    dot_product = 0.0f;
    #pragma unroll
    for (int d = 0; d < D; d++) {
      dot_product += q_row[d] * kt[k][d];
    }
    scores[k] = dot_product * inv_sqrt_d;
  }
}

/*============================================================================
 * 3. Row softmax with causal option                                          *
 *===========================================================================*/
__forceinline__ __device__ void row_softmax(float scores[K_TILE],
                                            int q_row_idx,
                                            int k_row_idx,
                                            int N,
                                            bool causal,
                                            float& l,
                                            float& m) {
  // Apply causal masking if needed
  // TODO-REMOVE-START Q 1.3
  m = -1e30f;
  #pragma unroll
    for (int j = 0; j < K_TILE; ++j) {
      int col = k_row_idx + j;
      float v = (causal && col > q_row_idx || col >= N) ? -1e30f : scores[j];
      scores[j] = v;
      m = fmaxf(m, v);
    }
    l = 0.f;
  #pragma unroll
    for (int j = 0; j < K_TILE; ++j) {
      float e = __expf(scores[j] - m);
      scores[j] = e;
      l += e;
    }
    if (l == 0.f) {
      return;
    }
    float inv = 1.f / l;
  #pragma unroll
    for (int j = 0; j < K_TILE; ++j)
      scores[j] *= inv;
    // TODO-REMOVE-END
  }

template <int ROWS, int COLS>
__forceinline__ __device__ void load_kv_combined(const float* __restrict__ k_ptr,
                                                 const float* __restrict__ v_ptr,
                                                 int g_stride,
                                                 float* __restrict__ s_k_ptr,
                                                 float* __restrict__ s_v_ptr,
                                                 int s_stride,
                                                 int valid_rows) {
  int block_dim = blockDim.x;
  int thread_id = threadIdx.x;
  int total_elements = ROWS * COLS;
  
  // Load both K and V in a single pass
  #pragma unroll
  for (int i = thread_id; i < total_elements; i += block_dim) {
    int row_idx = i / COLS;
    int col_idx = i % COLS;
    
    if (row_idx < valid_rows && col_idx < D) {
      s_k_ptr[row_idx * s_stride + col_idx] = k_ptr[row_idx * g_stride + col_idx];
      s_v_ptr[row_idx * s_stride + col_idx] = v_ptr[row_idx * g_stride + col_idx];
    } else {
      s_k_ptr[row_idx * s_stride + col_idx] = 0.0f;
      s_v_ptr[row_idx * s_stride + col_idx] = 0.0f;
    }
  }
}

/*============================================================================
 * 4. Complete Flash Attention Kernel                                       *
 *===========================================================================*/

__global__ void flash_fwd_kernel(const float* __restrict__ Q,
                                 const float* __restrict__ K,
                                 const float* __restrict__ V,
                                 float* __restrict__ O,
                                 int B,
                                 int N,
                                 bool causal) {
  

  // 1) Instantiate all shared memory arrays for Q, K, V
  __shared__ float s_q[Q_TILE][D];  
  __shared__ float s_k[K_TILE][D]; 
  __shared__ float s_v[K_TILE][D];  
  float S_i[K_TILE]; // scores
  
  // For loop parameters
  float alpha, beta;
  int kv_row_end;
  int kv_row_limit; // Limit for K and V rows in the current tile
  float P_k_V_k; // Partial result for K tile and V tile
  float m_k, l_k; // Max and sum for softmax for current K tile
  float m_i_new, l_i_new;  // New max and sum for softmax
  float m_i = -1e30f;  // Max score for softmax
  float l_i = 0.0f;  // Sum of softmax scores

  // 2) Get thread architecture ids
  int batch_idx = blockIdx.y;
  int q_block_idx = blockIdx.x;  
  int q_thread_idx = threadIdx.x;

  // 3) Calculate the global row index for Q
  int q_start = q_block_idx * Q_TILE;  // Start index for Q tile
  int q_row_idx = q_start + q_thread_idx;
  float o_i[D] = {0};  // Output tile for current query row
  
  // 4) Load Q tile into Shared Memory s_q
  int q_end = min(q_start + Q_TILE, N);
  int num_rows = q_end - q_start;


  load_g2s<Q_TILE, D>(Q + batch_idx * N * D + q_start * D, D, &s_q[0][0], D, num_rows);
  __syncthreads();  
  bool in_bounded_q_row = (q_row_idx < N); // Check if the Q row is in bounds

  #pragma unroll                                
  for (int start_kv_idx = 0; start_kv_idx < N; start_kv_idx += K_TILE){
    // 5) Compute the limits of the and V sequence lengths
    kv_row_end = min(start_kv_idx + K_TILE, N);  
    kv_row_limit = kv_row_end - start_kv_idx;  
    load_kv_combined<K_TILE, D>(K + batch_idx * N * D + start_kv_idx * D,
                                                 V + batch_idx * N * D + start_kv_idx * D,
                                                 D, &s_k[0][0], &s_v[0][0], D, kv_row_limit);
    __syncthreads();
    // 6) Loading shared memory for K and V tiles
    // load_g2s<K_TILE, D>(K + batch_idx * N * D + start_kv_idx * D, D, &s_k[0][0], D, kv_row_limit);
    // __syncthreads();
    // load_g2s<K_TILE, D>(V + batch_idx * N * D + start_kv_idx * D, D, &s_v[0][0], D, kv_row_limit); 
    // __syncthreads();  

    // 7) Here what I am trying to do is to ONLY compute the score values for the rows of Q that are in bounds. Notice that when loading shared memory, we may have updates on q_threads that are not in bounds, so we do not need to add these computations to the output. I am using this to perhaps avoid mistake errors but also to improve run-time performance
    if (in_bounded_q_row){
      qk_row(s_q[q_thread_idx], s_k, S_i);
      row_softmax(S_i, q_row_idx, start_kv_idx, N, causal, l_k, m_k);
     
      // Update running softmax statistics
      m_i_new = fmaxf(m_i, m_k);
      l_i_new = __expf(m_i - m_i_new) * l_i + __expf(m_k - m_i_new) * l_k;
      alpha = __expf(m_i - m_i_new) * l_i / l_i_new;
      beta = __expf(m_k - m_i_new) * l_k / l_i_new;
      m_i = m_i_new;
      l_i = l_i_new;

      #pragma unroll
      for (int j = 0; j < D; j++) {
        P_k_V_k = 0.0f;
        #pragma unroll  
        for (int t = 0; t < K_TILE; t++) {
          P_k_V_k += S_i[t] * s_v[t][j];
        }
        o_i[j] = alpha * o_i[j] + beta * P_k_V_k;  
      }
      
    }
  
    __syncthreads();
  }
  
  // 8) Write the output tile to global memory
  if (in_bounded_q_row) {
    #pragma unroll
    for (int j = 0; j < D; j++) {
      O[batch_idx * N * D + q_row_idx * D + j] = o_i[j];
    }
  }
}

/*============================================================================
 * 5. Host wrapper to launch the kernel                                     *
 *===========================================================================*/
extern "C" void flash_fwd(const float* Q,
                          const float* K,
                          const float* V,
                          float* O,
                          int B,  
                          int N,  
                          int D,  
                          bool causal) {
  assert(D == 32);
  int num_query_blocks = (N + Q_TILE - 1) / Q_TILE;  
  dim3 grid(num_query_blocks, B);
  dim3 block(Q_TILE);
  flash_fwd_kernel<<<grid, block>>>(Q, K, V, O, B, N, causal);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

}
}
