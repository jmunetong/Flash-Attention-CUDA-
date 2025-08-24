// add include guard
#ifndef DEVICE_FUNCTIONS_H
#define DEVICE_FUNCTIONS_H

#include <cuda.h>
#include <cuda_runtime.h>
#include "utils.h"

template <int ROWS, int COLS>
__device__ void load_g2s(const float* __restrict__ g_ptr,
                         int g_stride,
                         float* __restrict__ s_ptr,
                         int s_stride,
                         int valid_rows);

/*============================================================================
 * 2. Row GEMM (Q row × 32 K cols)                                            *
 *===========================================================================*/
template <int K_TILE, int BLOCK_D>
__device__ void qk_row(const float q_row[BLOCK_D],
                       const float kt[K_TILE][BLOCK_D],
                       float scores[K_TILE]);

/*============================================================================
 * 3. Row softmax with causal option                                          *
 *===========================================================================*/
template <int K_TILE>
__device__ void row_softmax(float scores[K_TILE],
                            int q_row_idx,
                            int k_row_idx,
                            int N,
                            bool causal,
                            float& m,
                            float& l);

#endif  // DEVICE_FUNCTIONS_H
