/**
 * BERT GEMM with WMMA Tensor Core Support
 * Optimized for A100 (sm_80) and Tensor Core capable GPUs
 * FP32 Input -> FP16 Compute (WMMA) -> FP32 Output
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <math.h>

using namespace nvcuda;

// =====================================================================
// WMMA Configuration
// =====================================================================
constexpr int WMMA_BLOCK_M = 64;
constexpr int WMMA_BLOCK_N = 64;
constexpr int WMMA_BLOCK_K = 16;

// =====================================================================
// GELU Device Functions
// =====================================================================
// Exact GELU using erf (matches PyTorch implementation)
__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678f));  // 0.70710678 = 1/sqrt(2)
}

// Approximate GELU using tanh (faster, less accurate)
__device__ __forceinline__ float gelu_approximate(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

// =====================================================================
// WMMA GEMM Kernel with Bias and GELU
// =====================================================================
template <bool UseBias, bool UseGelu, bool UseExactGelu, bool OutputFP32>
__global__ void bert_gemm_wmma_kernel(
    const half* __restrict__ A,   // [M, K] - FP16
    const half* __restrict__ B,   // [K, N] - FP16 (pre-transposed)
    const half* __restrict__ bias,// [N] - FP16 or nullptr
    void* __restrict__ C,         // [M, N] - float or half
    int M, int N, int K
) {
    // Warp and lane identification
    int warp_id = threadIdx.x >> 5;  // 0..3 (4 warps per block)
    int lane_id = threadIdx.x & 31;  // 0..31

    // Block position
    int block_row = blockIdx.y * WMMA_BLOCK_M;
    int block_col = blockIdx.x * WMMA_BLOCK_N;

    // Warp position within block (2x2 warps)
    int warp_row = (warp_id >> 1);  // 0,1
    int warp_col = (warp_id & 1);   // 0,1

    // Global position
    int c_row = block_row + warp_row * 32;
    int c_col = block_col + warp_col * 32;

    // Initialize accumulator fragments (2x2 WMMA tiles per warp)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    // K dimension iteration (must be multiple of 16 for WMMA)
    const int k_tiles = (K + 15) / 16;

    for (int k_tile = 0; k_tile < k_tiles; k_tile++) {
        int k0 = k_tile * 16;

        // Check if this K tile is valid
        if (k0 + 15 >= K) break;

        #pragma unroll
        for (int i = 0; i < 2; i++) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                // Check bounds
                if (c_row + i * 16 < M && c_col + j * 16 < N) {
                    // Load matrix fragments
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;

                    const half* a_ptr = A + (c_row + i * 16) * K + k0;
                    const half* b_ptr = B + k0 * N + (c_col + j * 16);

                    wmma::load_matrix_sync(a_frag, a_ptr, K);
                    wmma::load_matrix_sync(b_frag, b_ptr, N);

                    // Matrix multiply-accumulate
                    wmma::mma_sync(acc[i][j], a_frag, b_frag, acc[i][j]);
                }
            }
        }
    }

    // Shared memory for storing WMMA results before global write
    __shared__ float s_out[4][256];  // 4 warps, 16x16 = 256 per warp
    float* warp_out = s_out[warp_id];

    // Store results and apply bias/GELU
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            // Store WMMA result to shared memory
            wmma::store_matrix_sync(warp_out, acc[i][j], 16, wmma::mem_row_major);

            int base_r = c_row + i * 16;
            int base_c = c_col + j * 16;

            // Each thread in warp handles multiple elements
            for (int idx = lane_id; idx < 256; idx += 32) {
                int r = idx >> 4;  // 0..15
                int c = idx & 15;  // 0..15

                // Boundary check
                if (base_r + r < M && base_c + c < N) {
                    float v = warp_out[idx];

                    // Add bias
                    if constexpr (UseBias) {
                        v += __half2float(bias[base_c + c]);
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
                    int out_idx = (base_r + r) * N + (base_c + c);
                    if constexpr (OutputFP32) {
                        reinterpret_cast<float*>(C)[out_idx] = v;
                    } else {
                        reinterpret_cast<half*>(C)[out_idx] = __float2half_rn(v);
                    }
                }
            }
        }
    }
}

// =====================================================================
// Host Function: bert_gemm_wmma_forward
// =====================================================================
torch::Tensor bert_gemm_wmma_forward(
    torch::Tensor input,                  // FP32, [M, K]
    torch::Tensor weight,                 // FP32, [K, N] (pre-transposed)
    c10::optional<torch::Tensor> bias,    // FP32, [N] or null
    bool use_gelu,                         // true for FFN1
    bool use_exact_gelu,                   // true for exact GELU (erf), false for approximate (tanh)
    bool output_fp32                       // true for FP32 output
) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kHalf,
                "input must be FP32 or FP16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kHalf,
                "weight must be FP32 or FP16");
    TORCH_CHECK(input.is_contiguous());
    TORCH_CHECK(weight.is_contiguous());

    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(1);

    TORCH_CHECK(K % 16 == 0, "K must be multiple of 16 for WMMA");
    TORCH_CHECK(N % 16 == 0, "N must be multiple of 16 for WMMA");

    // Convert to FP16 for WMMA computation
    auto input_half = (input.scalar_type() == at::kHalf) ? input : input.to(torch::kHalf);
    auto weight_half = (weight.scalar_type() == at::kHalf) ? weight : weight.to(torch::kHalf);

    const half* A = reinterpret_cast<const half*>(input_half.data_ptr<at::Half>());
    const half* B = reinterpret_cast<const half*>(weight_half.data_ptr<at::Half>());

    // Handle bias
    const half* bias_ptr = nullptr;
    torch::Tensor bias_half;
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda());
        TORCH_CHECK(bias->scalar_type() == at::kFloat || bias->scalar_type() == at::kHalf);
        TORCH_CHECK(bias->numel() == N);
        bias_half = (bias->scalar_type() == at::kHalf) ? *bias : bias->to(torch::kHalf);
        bias_ptr = reinterpret_cast<const half*>(bias_half.data_ptr<at::Half>());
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

    // Launch configuration
    dim3 block(128);  // 4 warps * 32 threads
    dim3 grid((N + WMMA_BLOCK_N - 1) / WMMA_BLOCK_N,
              (M + WMMA_BLOCK_M - 1) / WMMA_BLOCK_M);

    // Dispatch based on template parameters
    if (bias_ptr) {
        if (use_gelu) {
            if (use_exact_gelu) {
                if (output_fp32) {
                    bert_gemm_wmma_kernel<true, true, true, true><<<grid, block>>>(
                        A, B, bias_ptr, C, M, N, K);
                } else {
                    bert_gemm_wmma_kernel<true, true, true, false><<<grid, block>>>(
                        A, B, bias_ptr, C, M, N, K);
                }
            } else {
                if (output_fp32) {
                    bert_gemm_wmma_kernel<true, true, false, true><<<grid, block>>>(
                        A, B, bias_ptr, C, M, N, K);
                } else {
                    bert_gemm_wmma_kernel<true, true, false, false><<<grid, block>>>(
                        A, B, bias_ptr, C, M, N, K);
                }
            }
        } else {
            if (output_fp32) {
                bert_gemm_wmma_kernel<true, false, false, true><<<grid, block>>>(
                    A, B, bias_ptr, C, M, N, K);
            } else {
                bert_gemm_wmma_kernel<true, false, false, false><<<grid, block>>>(
                    A, B, bias_ptr, C, M, N, K);
            }
        }
    } else {
        if (use_gelu) {
            if (use_exact_gelu) {
                if (output_fp32) {
                    bert_gemm_wmma_kernel<false, true, true, true><<<grid, block>>>(
                        A, B, nullptr, C, M, N, K);
                } else {
                    bert_gemm_wmma_kernel<false, true, true, false><<<grid, block>>>(
                        A, B, nullptr, C, M, N, K);
                }
            } else {
                if (output_fp32) {
                    bert_gemm_wmma_kernel<false, true, false, true><<<grid, block>>>(
                        A, B, nullptr, C, M, N, K);
                } else {
                    bert_gemm_wmma_kernel<false, true, false, false><<<grid, block>>>(
                        A, B, nullptr, C, M, N, K);
                }
            }
        } else {
            if (output_fp32) {
                bert_gemm_wmma_kernel<false, false, false, true><<<grid, block>>>(
                    A, B, nullptr, C, M, N, K);
            } else {
                bert_gemm_wmma_kernel<false, false, false, false><<<grid, block>>>(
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
    m.def("bert_gemm_wmma_forward",
        [](torch::Tensor input,
           torch::Tensor weight,
           c10::optional<torch::Tensor> bias,
           bool use_gelu,
           bool use_exact_gelu,
           bool output_fp32) {
            return bert_gemm_wmma_forward(input, weight, bias, use_gelu, use_exact_gelu, output_fp32);
        },
        py::arg("input"),
        py::arg("weight"),
        py::arg("bias") = py::none(),
        py::arg("use_gelu") = false,
        py::arg("use_exact_gelu") = true,
        py::arg("output_fp32") = true
    );
}
