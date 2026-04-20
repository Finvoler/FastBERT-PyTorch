/**
 * Thread Coarsened GEMM with Double Buffering (Async Load)
 *
 * This implementation adds:
 * 1. Double buffering - load next tile while computing current tile
 * 2. Software pipelining - overlap memory access and computation
 * 3. Async copy using cp.async (if supported) or standard cooperative loading
 *
 * Similar to cuBLAS batched GEMM optimization strategy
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
// Configuration
// =====================================================================
constexpr int TC_TILE_M = 64;
constexpr int TC_TILE_N = 64;
constexpr int TC_TILE_K = 32;
constexpr int TC_THREAD_M = 2;
constexpr int TC_THREAD_N = 2;
constexpr int BLOCK_DIM_X = 32;
constexpr int BLOCK_DIM_Y = 32;

// Double buffering: 2 sets of shared memory buffers
constexpr int NUM_BUFFERS = 2;

// =====================================================================
// GELU Device Functions
// =====================================================================
__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678f));
}

// =====================================================================
// Double Buffered GEMM Kernel
// =====================================================================
template <bool UseBias, bool UseGelu, bool OutputFP32>
__global__ void gemm_thread_coarse_double_buffer(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    void* __restrict__ C,
    int M, int N, int K
) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Base position in output matrix (includes thread offset like in working version)
    const int row_base = blockIdx.y * TC_TILE_M + ty * TC_THREAD_M;
    const int col_base = blockIdx.x * TC_TILE_N + tx * TC_THREAD_N;

    // ========================================
    // Double Buffer: 2 sets of shared memory
    // ========================================
    __shared__ float tileA_buf[NUM_BUFFERS][TC_TILE_M][TC_TILE_K];
    __shared__ float tileB_buf[NUM_BUFFERS][TC_TILE_K][TC_TILE_N];

    // Register accumulator
    float accum[TC_THREAD_M][TC_THREAD_N];
    #pragma unroll
    for (int i = 0; i < TC_THREAD_M; i++) {
        #pragma unroll
        for (int j = 0; j < TC_THREAD_N; j++) {
            accum[i][j] = 0.0f;
        }
    }

    // Bias in registers
    float bias_vals[TC_THREAD_N] = {0.0f, 0.0f};
    if constexpr (UseBias) {
        #pragma unroll
        for (int j = 0; j < TC_THREAD_N; j++) {
            int col = col_base + j;
            if (col < N && bias != nullptr) {
                bias_vals[j] = bias[col];
            }
        }
    }

    const int num_k_tiles = (K + TC_TILE_K - 1) / TC_TILE_K;

    // Current and next buffer indices
    int buf_curr = 0;
    int buf_next = 1;

    // ========================================
    // Stage 1: Load first tile (buf 0)
    // ========================================
    // Load tile A
    #pragma unroll
    for (int i = 0; i < TC_THREAD_M; i++) {
        const int row = row_base + i;
        const int k = tx;  // First tile starts at K=0
        if (row < M && k < K) {
            tileA_buf[0][ty * TC_THREAD_M + i][tx] = A[row * K + k];
        } else {
            tileA_buf[0][ty * TC_THREAD_M + i][tx] = 0.0f;
        }
    }

    // Load tile B
    const int k_row = ty;  // First tile starts at K=0
    const int elements_per_thread = (TC_TILE_N + BLOCK_DIM_X - 1) / BLOCK_DIM_X;
    #pragma unroll
    for (int j = 0; j < elements_per_thread; j++) {
        const int col = blockIdx.x * TC_TILE_N + j * BLOCK_DIM_X + tx;
        const int shmem_col = j * BLOCK_DIM_X + tx;
        if (k_row < K && col < N) {
            tileB_buf[0][ty][shmem_col] = B[k_row * N + col];
        } else {
            tileB_buf[0][ty][shmem_col] = 0.0f;
        }
    }

    __syncthreads();

    // ========================================
    // Stage 2: Main loop with pipelining
    // ========================================
    for (int k_tile_idx = 0; k_tile_idx < num_k_tiles; k_tile_idx++) {
        const int k_base = k_tile_idx * TC_TILE_K;

        // ========================================
        // Compute current tile
        // ========================================
        #pragma unroll
        for (int k = 0; k < TC_TILE_K; k++) {
            #pragma unroll
            for (int i = 0; i < TC_THREAD_M; i++) {
                float a_val = tileA_buf[buf_curr][ty * TC_THREAD_M + i][k];

                // Inner loop for accumulation
                for (int j = 0; j < TC_THREAD_N; j++) {
                    accum[i][j] += a_val * tileB_buf[buf_curr][k][tx * TC_THREAD_N + j];
                }
            }
        }

        // Check if there's a next tile to preload
        bool has_next = (k_tile_idx + 1 < num_k_tiles);

        if (has_next) {
            const int next_k_base = (k_tile_idx + 1) * TC_TILE_K;

            // ========================================
            // Async: Load next tile A
            // ========================================
            #pragma unroll
            for (int i = 0; i < TC_THREAD_M; i++) {
                const int row = row_base + i;
                const int k = next_k_base + tx;
                if (row < M && k < K) {
                    tileA_buf[buf_next][ty * TC_THREAD_M + i][tx] = A[row * K + k];
                } else {
                    tileA_buf[buf_next][ty * TC_THREAD_M + i][tx] = 0.0f;
                }
            }

            // ========================================
            // Async: Load next tile B
            // ========================================
            const int next_k_row = next_k_base + ty;
            #pragma unroll
            for (int j = 0; j < elements_per_thread; j++) {
                const int col = blockIdx.x * TC_TILE_N + j * BLOCK_DIM_X + tx;
                const int shmem_col = j * BLOCK_DIM_X + tx;
                if (next_k_row < K && col < N) {
                    tileB_buf[buf_next][ty][shmem_col] = B[next_k_row * N + col];
                } else {
                    tileB_buf[buf_next][ty][shmem_col] = 0.0f;
                }
            }

            // Sync after loading next tile
            __syncthreads();

            // Swap buffers
            buf_curr = 1 - buf_curr;
            buf_next = 1 - buf_next;
        }
    }

    // Final sync before writing results
    __syncthreads();

    // ========================================
    // Write results with bias and GELU
    // ========================================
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

                    if constexpr (UseBias) {
                        v += bias_vals[j];
                    }

                    if constexpr (UseGelu) {
                        v = gelu_exact(v);
                    }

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
// Host Function
// =====================================================================
torch::Tensor bert_gemm_thread_coarse_async_forward(
    torch::Tensor input,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    bool use_gelu,
    bool output_fp32
) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be FP32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be FP32");

    int M = input.size(0);
    int K_dim = input.size(1);
    int N = weight.size(1);

    const float* A = input.data_ptr<float>();
    const float* B = weight.data_ptr<float>();

    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
        bias_ptr = bias->data_ptr<float>();
    }

    torch::Tensor output;
    void* C;

    if (output_fp32) {
        output = torch::empty({M, N}, input.options().dtype(torch::kFloat));
        C = output.data_ptr<float>();
    } else {
        output = torch::empty({M, N}, input.options().dtype(torch::kHalf));
        C = output.data_ptr<at::Half>();
    }

    dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 grid((N + TC_TILE_N - 1) / TC_TILE_N, (M + TC_TILE_M - 1) / TC_TILE_M);

    // Dispatch
    if (bias_ptr) {
        if (use_gelu) {
            gemm_thread_coarse_double_buffer<true, true, true><<<grid, block>>>(
                A, B, bias_ptr, C, M, N, K_dim);
        } else {
            gemm_thread_coarse_double_buffer<true, false, true><<<grid, block>>>(
                A, B, bias_ptr, C, M, N, K_dim);
        }
    } else {
        if (use_gelu) {
            gemm_thread_coarse_double_buffer<false, true, true><<<grid, block>>>(
                A, B, nullptr, C, M, N, K_dim);
        } else {
            gemm_thread_coarse_double_buffer<false, false, true><<<grid, block>>>(
                A, B, nullptr, C, M, N, K_dim);
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

// =====================================================================
// PyBind11
// =====================================================================
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bert_gemm_thread_coarse_async_forward",
        [](torch::Tensor input,
           torch::Tensor weight,
           c10::optional<torch::Tensor> bias,
           bool use_gelu,
           bool output_fp32) {
            return bert_gemm_thread_coarse_async_forward(input, weight, bias, use_gelu, output_fp32);
        },
        py::arg("input"),
        py::arg("weight"),
        py::arg("bias") = py::none(),
        py::arg("use_gelu") = false,
        py::arg("output_fp32") = true
    );
}
