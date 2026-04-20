/**
 * Thread Coarsened GEMM with Bias and GELU Support (PyTorch Extension)
 * Optimized for A100 (sm_80)
 * Data Type: FP32 throughout
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <math.h>

// =====================================================================
// Configuration (optimized for register usage)
// =====================================================================
constexpr int TC_TILE_M = 64;
constexpr int TC_TILE_N = 64;
constexpr int TC_TILE_K = 32;
constexpr int TC_THREAD_M = 2;
constexpr int TC_THREAD_N = 2;
constexpr int BLOCK_DIM_X = 32;
constexpr int BLOCK_DIM_Y = 32;

// =====================================================================
// GELU Device Functions
// =====================================================================
// Approximate GELU using tanh (faster, less accurate)
__device__ __forceinline__ float gelu_approximate(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

// Exact GELU using erf (slower, matches PyTorch implementation)
__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678f));  // 0.70710678 = 1/sqrt(2)
}

// =====================================================================
// Thread Coarsened GEMM with Bias and GELU
// =====================================================================
template <bool UseBias, bool UseGelu, bool UseExactGelu, bool OutputFP32>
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
    float bias_vals[TC_THREAD_N] = {0.0f, 0.0f};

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
        // Load tile B (cooperative, contiguous access) - FIXED VERSION
        // ============================================================
        const int k_row = k_base + ty;
        const int elements_per_thread = (TC_TILE_N + BLOCK_DIM_X - 1) / BLOCK_DIM_X;  // = 2

        #pragma unroll
        for (int j = 0; j < elements_per_thread; j++) {
            const int col = blockIdx.x * TC_TILE_N + j * BLOCK_DIM_X + tx;
            const int shmem_col = j * BLOCK_DIM_X + tx;

            if (k_row < K && col < N) {
                tileB[ty][shmem_col] = B[k_row * N + col];
            } else {
                tileB[ty][shmem_col] = 0.0f;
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
                        if constexpr (UseExactGelu) {
                            v = gelu_exact(v);
                        } else {
                            v = gelu_approximate(v);
                        }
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
// <UseBias, UseGelu, UseExactGelu, OutputFP32>
template __global__ void gemm_thread_coarse<false, false, false, true>(
    const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<true, false, false, true>(
    const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<true, true, false, true>(
    const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<true, true, true, true>(
    const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<true, false, false, false>(
    const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<true, true, false, false>(
    const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<true, true, true, false>(
    const float*, const float*, const float*, void*, int, int, int);

// =====================================================================
// Host Function: bert_gemm_thread_coarse_forward
// =====================================================================
torch::Tensor bert_gemm_thread_coarse_forward(
    torch::Tensor input,                  // FP32, [M, K]
    torch::Tensor weight,                 // FP32, [K, N] (transposed)
    c10::optional<torch::Tensor> bias,    // FP32, [N] or null
    bool use_gelu,                         // true for FFN1
    bool use_exact_gelu,                   // true for erf-based, false for tanh approximation
    bool output_fp32                      // true for FP32 output, false for FP16 output
) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be FP32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be FP32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");

    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(1);

    // Get pointers
    const float* A = input.data_ptr<float>();
    const float* B = weight.data_ptr<float>();
    
    // Handle bias
    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda());
        TORCH_CHECK(bias->scalar_type() == at::kFloat);
        TORCH_CHECK(bias->numel() == N);
        bias_ptr = bias->data_ptr<float>();
    }

    // Allocate output
    torch::Tensor output;
    void* C;

    if (output_fp32) {
        output = torch::empty({M, N}, input.options().dtype(torch::kFloat));
        C = output.data_ptr<float>();
    } else {
        output = torch::empty({M, N}, input.options().dtype(torch::kHalf));
        C = output.data_ptr<at::Half>();
    }

    // Launch config
    dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 grid((N + TC_TILE_N - 1) / TC_TILE_N, (M + TC_TILE_M - 1) / TC_TILE_M);

    // Dispatch based on options
    // <UseBias, UseGelu, UseExactGelu, OutputFP32>
    if (bias_ptr) {
        if (use_gelu) {
            if (use_exact_gelu) {
                if (output_fp32) {
                    gemm_thread_coarse<true, true, true, true><<<grid, block>>>(
                        A, B, bias_ptr, C, M, N, K);
                } else {
                    gemm_thread_coarse<true, true, true, false><<<grid, block>>>(
                        A, B, bias_ptr, C, M, N, K);
                }
            } else {
                if (output_fp32) {
                    gemm_thread_coarse<true, true, false, true><<<grid, block>>>(
                        A, B, bias_ptr, C, M, N, K);
                } else {
                    gemm_thread_coarse<true, true, false, false><<<grid, block>>>(
                        A, B, bias_ptr, C, M, N, K);
                }
            }
        } else {
            if (output_fp32) {
                gemm_thread_coarse<true, false, false, true><<<grid, block>>>(
                    A, B, bias_ptr, C, M, N, K);
            } else {
                gemm_thread_coarse<true, false, false, false><<<grid, block>>>(
                    A, B, bias_ptr, C, M, N, K);
            }
        }
    } else {
        if (use_gelu) {
            if (use_exact_gelu) {
                if (output_fp32) {
                    gemm_thread_coarse<false, true, true, true><<<grid, block>>>(
                        A, B, nullptr, C, M, N, K);
                } else {
                    gemm_thread_coarse<false, true, true, false><<<grid, block>>>(
                        A, B, nullptr, C, M, N, K);
                }
            } else {
                if (output_fp32) {
                    gemm_thread_coarse<false, true, false, true><<<grid, block>>>(
                        A, B, nullptr, C, M, N, K);
                } else {
                    gemm_thread_coarse<false, true, false, false><<<grid, block>>>(
                        A, B, nullptr, C, M, N, K);
                }
            }
        } else {
            if (output_fp32) {
                gemm_thread_coarse<false, false, false, true><<<grid, block>>>(
                    A, B, nullptr, C, M, N, K);
            } else {
                gemm_thread_coarse<false, false, false, false><<<grid, block>>>(
                    A, B, nullptr, C, M, N, K);
            }
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

// =====================================================================
// PyBind11
// =====================================================================
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bert_gemm_thread_coarse_forward",
        [](torch::Tensor input,
           torch::Tensor weight,
           c10::optional<torch::Tensor> bias,
           bool use_gelu,
           bool use_exact_gelu,
           bool output_fp32) {
            return bert_gemm_thread_coarse_forward(input, weight, bias, use_gelu, use_exact_gelu, output_fp32);
        },
        py::arg("input"),
        py::arg("weight"),
        py::arg("bias") = py::none(),
        py::arg("use_gelu") = false,
        py::arg("use_exact_gelu") = true,
        py::arg("output_fp32") = true
    );
}
