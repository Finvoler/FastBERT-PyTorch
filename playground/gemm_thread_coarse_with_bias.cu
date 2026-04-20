/**
 * Thread Coarsened GEMM with Bias and GELU Support
 * Optimized for A100 (sm_80)
 * Data Type: FP32 throughout
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdlib.h>
#include <math.h>

// =====================================================================
// Configuration
// =====================================================================
constexpr int TC_TILE_M = 128;
constexpr int TC_TILE_N = 128;
constexpr int TC_TILE_K = 32;
constexpr int TC_THREAD_M = 4;
constexpr int TC_THREAD_N = 4;
constexpr int BLOCK_DIM_X = 32;
constexpr int BLOCK_DIM_Y = 32;

// =====================================================================
// GELU Device Function
// =====================================================================
__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

// =====================================================================
// Thread Coarsened GEMM with Bias and GELU
// =====================================================================
template <bool UseBias, bool UseGelu, bool OutputFP32>
__global__ void gemm_thread_coarse(
    const float* __restrict__ A,   // [M, K]
    const float* __restrict__ B,   // [K, N]
    const float* __restrict__ bias, // [N] or nullptr
    void* __restrict__ C,       // [M, N] - float or half
    int M, int N, int K
) {
    // Shared memory for tiles only (no bias caching)
    __shared__ float tileA[TC_TILE_M][TC_TILE_K];
    __shared__ float tileB[TC_TILE_K][TC_TILE_N];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BLOCK_DIM_X + tx;

    // Register accumulator
    float accum[TC_THREAD_M][TC_THREAD_N];
    #pragma unroll
    for (int i = 0; i < TC_THREAD_M; i++) {
        #pragma unroll
        for (int j = 0; j < TC_THREAD_N; j++) {
            accum[i][j] = 0.0f;
        }
    }

    // Base position in output matrix
    const int row_base = blockIdx.y * TC_TILE_M + ty * TC_THREAD_M;
    const int col_base = blockIdx.x * TC_TILE_N + tx * TC_THREAD_N;

    // Bias values in registers (direct load from global memory)
    float bias_vals[TC_THREAD_N] = {0.0f, 0.0f, 0.0f, 0.0f};
    
    // ====================================================================
    // Direct bias loading to registers (no shared memory)
    // ====================================================================
    if constexpr (UseBias) {
        #pragma unroll
        for (int j = 0; j < TC_THREAD_N; j++) {
            int col = col_base + j;
            if (col < N && bias != nullptr) {
                bias_vals[j] = bias[col];
            }
        }
    }

    // Number of K tiles
    const int num_k_tiles = (K + TC_TILE_K - 1) / TC_TILE_K;

    // ====================================================================
    // Main K loop
    // ====================================================================
    for (int k_tile_idx = 0; k_tile_idx < num_k_tiles; k_tile_idx++) {
        const int k_base = k_tile_idx * TC_TILE_K;

        // ============================================================
        // Load tile A
        // ============================================================
        #pragma unroll
        for (int i = 0; i < TC_THREAD_M; i++) {
            const int row = row_base + i;
            const int k = k_base + tx;
            if (row < M && k < K) {
                tileA[ty * TC_THREAD_M + i][tx] = A[row * K + k];
            } else {
                tileA[ty * TC_THREAD_M + i][tx] = 0.0f;
            }
        }

        // ============================================================
        // Load tile B (cooperative, contiguous access)
        // ============================================================
        const int k_row = k_base + ty;
        #pragma unroll
        for (int j = 0; j < TC_THREAD_N; j++) {
            const int col = blockIdx.x * TC_TILE_N + BLOCK_DIM_X * j + tx;
            if (k_row < K && col < N) {
                tileB[ty][BLOCK_DIM_X * j + tx] = B[k_row * N + col];
            } else {
                tileB[ty][BLOCK_DIM_X * j + tx] = 0.0f;
            }
        }

        __syncthreads();

        // ============================================================
        // Compute
        // ============================================================
        #pragma unroll
        for (int k = 0; k < TC_TILE_K; k++) {
            #pragma unroll
            for (int i = 0; i < TC_THREAD_M; i++) {
                float a_val = tileA[ty * TC_THREAD_M + i][k];
                #pragma unroll
                for (int j = 0; j < TC_THREAD_N; j++) {
                    accum[i][j] += a_val * tileB[k][tx * TC_THREAD_N + j];
                }
            }
        }

        __syncthreads();
    }

    // ====================================================================
    // Write results with bias and GELU
    // ====================================================================
    #pragma unroll
    for (int i = 0; i < TC_THREAD_M; i++) {
        const int row = row_base + i;
        if (row < M) {
            #pragma unroll
            for (int j = 0; j < TC_THREAD_N; j++) {
                const int col = col_base + j;
                if (col < N) {
                    int idx = row * N + col;
                    float v = accum[i][j];
                    
                    // Add bias
                    if constexpr (UseBias) {
                        v += bias_vals[j];
                    }
                    
                    // Apply GELU
                    if constexpr (UseGelu) {
                        v = gelu(v);
                    }
                    
                    // Write output
                    if constexpr (OutputFP32) {
                        reinterpret_cast<float*>(C)[idx] = v;
                    } else {
                        reinterpret_cast<half*>(C)[idx] = __float2half_rn(v);
                    }
                }
            }
        }
    }
}

// =====================================================================
// Explicit template instantiations
// =====================================================================
// 1. Without bias, without GELU, FP32 output
template __global__ void gemm_thread_coarse<false, false, true>(
    const float*, const float*, const float*, void*, int, int, int);

// 2. With bias, without GELU, FP32 output
template __global__ void gemm_thread_coarse<true, false, true>(
    const float*, const float*, const float*, void*, int, int, int);

// 3. With bias, with GELU, FP32 output
template __global__ void gemm_thread_coarse<true, true, true>(
    const float*, const float*, const float*, void*, int, int, int);

// 4. With bias, without GELU, FP16 output
template __global__ void gemm_thread_coarse<true, false, false>(
    const float*, const float*, const float*, void*, int, int, int);

// 5. With bias, with GELU, FP16 output
template __global__ void gemm_thread_coarse<true, true, false>(
    const float*, const float*, const float*, void*, int, int, int);
