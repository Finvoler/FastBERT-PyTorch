#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAMathCompat.h>

using namespace nvcuda;

constexpr int BM = 64;   // Block M height
constexpr int BN = 64;   // Block N width  
constexpr int BK = 16;   // Block K depth
constexpr int TM = 8;    // Tile M per thread
constexpr int TN = 8;    // Tile N per thread

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

// template <bool UseBias, bool UseGelu>
// __global__ void bert_gemm_wmma(
//     const half* A,
//     const half* B,
//     const half* bias,
//     half* C,
//     int M, int N, int K
// ) {
//     int warp_id = threadIdx.x >> 5;   // 0..3
//     int lane_id = threadIdx.x & 31;

//     int block_row = blockIdx.y * 64;
//     int block_col = blockIdx.x * 64;

//     int warp_row = warp_id >> 1;  // 0,1
//     int warp_col = warp_id & 1;   // 0,1

//     int c_row = block_row + warp_row * 32;
//     int c_col = block_col + warp_col * 32;

//     wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
//     #pragma unroll
//     for(int i=0;i<2;i++)
//         for(int j=0;j<2;j++)
//             wmma::fill_fragment(acc[i][j], 0.0f);

//     wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_frag;
//     wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b_frag;

//     for(int k0=0;k0<K;k0+=16){
//         #pragma unroll
//         for(int i=0;i<2;i++){
//             #pragma unroll
//             for(int j=0;j<2;j++){
//                 const half* a_ptr = A + (c_row + i*16) * K + k0;
//                 const half* b_ptr = B + k0 * N + (c_col + j*16);
//                 wmma::load_matrix_sync(a_frag, a_ptr, K);
//                 wmma::load_matrix_sync(b_frag, b_ptr, N);
//                 wmma::mma_sync(acc[i][j], a_frag, b_frag, acc[i][j]);
//             }
//         }
//     }

//     __shared__ float s_out[4][16 * 16];
//     float* warp_out = s_out[warp_id];

//     #pragma unroll
//     for(int i=0;i<2;i++){
//         #pragma unroll
//         for(int j=0;j<2;j++){
//             wmma::store_matrix_sync(warp_out, acc[i][j], 16, wmma::mem_row_major);

//             int base_r = c_row + i*16;
//             int base_c = c_col + j*16;
            
//             for(int idx = lane_id; idx < 256; idx += 32){
//                 int r = idx >> 4;
//                 int c = idx & 15;

//                 float v = warp_out[r*16 + c];

//                 if constexpr (UseBias) {
//                     int col = base_c + c;
//                     v += __half2float(bias[col]);
//                 }

//                 if constexpr (UseGelu) {
//                     v = gelu(v);
//                     C[(base_r + r) * N + (base_c + c)] = v;
//                 } else {
//                     C[(base_r + r) * N + (base_c + c)] = __float2half_rn(v);
//                 }

                
//             }
//         }
//     }
// }

template <bool UseBias, bool UseGelu, bool OutputFP32>
__global__ void bert_gemm_wmma(
    const half* A,
    const half* B,
    const half* bias,
    void* C,
    int M, int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;

    int block_row = blockIdx.y * 64;
    int block_col = blockIdx.x * 64;

    int warp_row = warp_id >> 1;
    int warp_col = warp_id & 1;

    int c_row = block_row + warp_row * 32;
    int c_col = block_col + warp_col * 32;

    wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
    #pragma unroll
    for(int i=0;i<2;i++)
        for(int j=0;j<2;j++)
            wmma::fill_fragment(acc[i][j], 0.0f);

    for(int k0=0;k0<K;k0+=16){
        if (k0 + 15 >= K) break;

        #pragma unroll
        for(int i=0;i<2;i++){
            #pragma unroll
            for(int j=0;j<2;j++){
                if (c_row + i*16 < M && c_col + j*16 < N) {
                    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_frag;
                    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b_frag;

                    const half* a_ptr = A + (c_row + i*16) * K + k0;
                    const half* b_ptr = B + k0 * N + (c_col + j*16);

                    wmma::load_matrix_sync(a_frag, a_ptr, K);
                    wmma::load_matrix_sync(b_frag, b_ptr, N);
                    wmma::mma_sync(acc[i][j], a_frag, b_frag, acc[i][j]);
                }
            }
        }
    }

    __shared__ float s_out[4][256];
    float* warp_out = s_out[warp_id];

    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int j=0;j<2;j++){
            wmma::store_matrix_sync(warp_out, acc[i][j], 16, wmma::mem_row_major);

            int base_r = c_row + i*16;
            int base_c = c_col + j*16;

            for(int idx = lane_id; idx < 256; idx += 32){
                int r = idx >> 4;
                int c = idx & 15;

                if (base_r + r < M && base_c + c < N) {
                    float v = warp_out[idx];

                    if constexpr (UseBias)
                        v += __half2float(bias[base_c + c]);

                    if constexpr (UseGelu)
                        v = gelu(v);

                    int out_idx = (base_r + r) * N + (base_c + c);

                    if constexpr (OutputFP32)
                        reinterpret_cast<float*>(C)[out_idx] = v;
                    else
                        reinterpret_cast<half*>(C)[out_idx] = __float2half_rn(v);
                }
            }
        }
    }
}


// ================================================================
// Host Function
// ================================================================
// torch::Tensor bert_gemm_forward(
//     torch::Tensor input,
//     torch::Tensor weight,
//     c10::optional<torch::Tensor> bias,
//     bool use_gelu
// ) {
//     TORCH_CHECK(input.is_cuda(), "input must be CUDA");
//     TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
//     TORCH_CHECK(input.is_contiguous());
//     TORCH_CHECK(weight.is_contiguous());
//     TORCH_CHECK(input.scalar_type() == at::kHalf);
//     TORCH_CHECK(weight.scalar_type() == at::kHalf);

//     int M = input.size(0);
//     int K = input.size(1);
//     int N = weight.size(1);

//     // auto input_half  = input.to(torch::kHalf);
//     // auto weight_half = weight.to(torch::kHalf);

//     const half* bias_ptr = nullptr;

//     if (bias.has_value()) {
//         bias_ptr = reinterpret_cast<const half*>(bias.data_ptr<at::Half>());
//     }

//     auto output = torch::empty({M, N}, input.options().dtype(torch::kHalf));

//     dim3 block(128);
//     dim3 grid((N + 63) / 64, (M + 63) / 64);

//     const half* A = reinterpret_cast<const half*>(input.data_ptr<at::Half>());
//     const half* B = reinterpret_cast<const half*>(weight.data_ptr<at::Half>());
//     half* C = reinterpret_cast<half*>(output.data_ptr<at::Half>());

//     // ---------------- dispatch ----------------
//     if (bias_ptr) {
//         if (use_gelu) {
//             bert_gemm_wmma<true, true><<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
//         } else {
//             bert_gemm_wmma<true, false><<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
//         }
//     } else {
//         if (use_gelu) {
//             bert_gemm_wmma<false, true><<<grid, block>>>(A, B, nullptr, C, M, N, K);
//         } else {
//             bert_gemm_wmma<false, false><<<grid, block>>>(A, B, nullptr, C, M, N, K);
//         }
//     }

//     C10_CUDA_KERNEL_LAUNCH_CHECK();
//     return output;
// }

torch::Tensor bert_gemm_forward(
    torch::Tensor input,                  // FP16, [M, K]
    torch::Tensor weight,                 // FP16, [K, N] (pre-transposed)
    c10::optional<torch::Tensor> bias,    // FP16, [N] or null
    bool use_gelu,                         // true for FFN1
    bool output_fp32                      // true for FFN2
) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kHalf, "input must be FP16");
    TORCH_CHECK(weight.scalar_type() == at::kHalf, "weight must be FP16");
    TORCH_CHECK(input.is_contiguous());
    TORCH_CHECK(weight.is_contiguous());

    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(1);

    TORCH_CHECK(K % 16 == 0, "K must be multiple of 16 for WMMA");
    TORCH_CHECK(N % 16 == 0, "N must be multiple of 16 for WMMA");

    const half* A = reinterpret_cast<const half*>(input.data_ptr<at::Half>());
    const half* B = reinterpret_cast<const half*>(weight.data_ptr<at::Half>());

    // ---------------- bias ----------------
    const half* bias_ptr = nullptr;
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda());
        TORCH_CHECK(bias->scalar_type() == at::kHalf);
        TORCH_CHECK(bias->numel() == N);
        bias_ptr = reinterpret_cast<const half*>(bias->data_ptr<at::Half>());
    }

    // ---------------- output ----------------
    torch::Tensor output;
    void* C;

    if (output_fp32) {
        output = torch::empty({M, N}, input.options().dtype(torch::kFloat));
        C = output.data_ptr<float>();
    } else {
        output = torch::empty({M, N}, input.options().dtype(torch::kHalf));
        C = output.data_ptr<at::Half>();
    }

    // ---------------- launch config ----------------
    dim3 block(128);  // 4 warps
    dim3 grid((N + 63) / 64, (M + 63) / 64);

    // ---------------- dispatch ----------------
    if (bias_ptr) {
        if (use_gelu) {
            if (output_fp32) {
                bert_gemm_wmma<true, true, true>
                    <<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
            } else {
                bert_gemm_wmma<true, true, false>
                    <<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
            }
        } else {
            if (output_fp32) {
                bert_gemm_wmma<true, false, true>
                    <<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
            } else {
                bert_gemm_wmma<true, false, false>
                    <<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
            }
        }
    } else {
        if (use_gelu) {
            if (output_fp32) {
                bert_gemm_wmma<false, true, true>
                    <<<grid, block>>>(A, B, nullptr, C, M, N, K);
            } else {
                bert_gemm_wmma<false, true, false>
                    <<<grid, block>>>(A, B, nullptr, C, M, N, K);
            }
        } else {
            if (output_fp32) {
                bert_gemm_wmma<false, false, true>
                    <<<grid, block>>>(A, B, nullptr, C, M, N, K);
            } else {
                bert_gemm_wmma<false, false, false>
                    <<<grid, block>>>(A, B, nullptr, C, M, N, K);
            }
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

// ================================================================
// PyBind11
// ================================================================
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bert_gemm_forward",
        [](torch::Tensor input,
           torch::Tensor weight,
           c10::optional<torch::Tensor> bias,
           bool use_gelu,
           bool output_fp32) {
            return bert_gemm_forward(input, weight, bias, use_gelu, output_fp32);
        },
        py::arg("input"),
        py::arg("weight"),
        py::arg("bias") = py::none(),
        py::arg("use_gelu") = false,
        py::arg("output_fp32") = true
    );
}

