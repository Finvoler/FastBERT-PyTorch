#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAMathCompat.h>

using namespace nvcuda;

// ================================================================
// A100 Optimized Tile Configuration
// ================================================================
constexpr int BM = 64;   // Block M height (reduced to fit in shared memory)
constexpr int BN = 64;   // Block N width (reduced to fit in shared memory)
constexpr int BK = 32;   // Block K depth (reduced to fit in shared memory)
constexpr int WM = 32;   // Warp M height (2x16 WMMA tiles)
constexpr int WN = 32;   // Warp N width (2x16 WMMA tiles)

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

// ================================================================
// Vectorized load from global memory (uint4 = 128-bit)
// ================================================================
__device__ __forceinline__ void load128(uint4* dst, const uint4* src) {
    *dst = *src;
}

// ================================================================
// Load a tile from global memory to shared memory (collaborative)
// Each thread loads 8 elements (128 bits) at a time
// ================================================================
__device__ __forceinline__ void load_global_to_shared(
    half* smem,           // Shared memory destination
    const half* gmem,     // Global memory source
    int rows, int cols,   // Tile dimensions
    int gmem_ld,          // Leading dimension of global matrix
    int row_offset,       // Row offset in global matrix
    int col_offset        // Column offset in global matrix
) {
    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    
    // Each thread loads 8 elements (128-bit vectorized load)
    int num_elements_per_thread = 8;
    int total_elements = rows * cols;
    int num_loads = (total_elements + num_elements_per_thread - 1) / num_elements_per_thread;
    
    for (int i = tid; i < num_loads; i += num_threads) {
        int linear_idx = i * num_elements_per_thread;
        if (linear_idx >= total_elements) break;
        
        int row = linear_idx / cols;
        int col = linear_idx % cols;
        
        if (row < rows && col < cols) {
            const half* src_ptr = gmem + (row_offset + row) * gmem_ld + (col_offset + col);
            half* dst_ptr = smem + row * cols + col;
            
            // Vectorized load: 8 half elements (128 bits)
            if (col + 8 <= cols && col + 8 <= gmem_ld - (col_offset + col)) {
                uint4* dst_vec = reinterpret_cast<uint4*>(dst_ptr);
                const uint4* src_vec = reinterpret_cast<const uint4*>(src_ptr);
                load128(dst_vec, src_vec);
            } else {
                // Fallback to element-wise load for boundary cases
                for (int j = 0; j < 8 && col + j < cols; ++j) {
                    dst_ptr[j] = src_ptr[j];
                }
            }
        }
    }
}

// ================================================================
// Main GEMM Kernel with Shared Memory Tiling
// ================================================================
template <bool UseBias, bool UseGelu, bool OutputFP32>
__global__ void bert_gemm_wmma_optimized(
    const half* __restrict__ A,
    const half* __restrict__ B,
    const half* __restrict__ bias,
    void* __restrict__ C,
    int M, int N, int K
) {
    int warp_id = threadIdx.x >> 5;   // 0..3
    int lane_id = threadIdx.x & 31;

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    int warp_row = warp_id >> 1;  // 0,1
    int warp_col = warp_id & 1;   // 0,1

    int c_row = block_row + warp_row * 32;
    int c_col = block_col + warp_col * 32;

    wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
    #pragma unroll
    for(int i=0;i<2;i++)
        for(int j=0;j<2;j++)
            wmma::fill_fragment(acc[i][j], 0.0f);

    // Shared memory buffers for A and B tiles
    __shared__ half sA[BM][BK];
    __shared__ half sB[BK][BN];

    for(int k0=0;k0<K;k0+=BK){
        int k_end = min(k0 + BK, K);
        
        // Load tile to shared memory collaboratively
        load_global_to_shared(&sA[0][0], A, BM, BK, K, block_row, k0);
        load_global_to_shared(&sB[0][0], B, BK, BN, N, k0, block_col);
        __syncthreads();
        
        // Compute using shared memory
        for(int k=k0;k<k_end;k+=16){
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b_frag;
            
            #pragma unroll
            for(int i=0;i<2;i++){
                #pragma unroll
                for(int j=0;j<2;j++){
                    int local_c_row = c_row + i*16;
                    int local_c_col = c_col + j*16;
                    
                    if (local_c_row < M && local_c_col < N) {
                        int a_smem_row = warp_row * 32 + (i << 4);
                        int a_smem_col = k - k0;
                        const half* a_ptr = &sA[a_smem_row][a_smem_col];
                        wmma::load_matrix_sync(a_frag, a_ptr, BK);
                        
                        int b_smem_row = k - k0;
                        int b_smem_col = warp_col * 32 + (j << 4);
                        const half* b_ptr = &sB[b_smem_row][b_smem_col];
                        wmma::load_matrix_sync(b_frag, b_ptr, BN);
                        
                        wmma::mma_sync(acc[i][j], a_frag, b_frag, acc[i][j]);
                    }
                }
            }
        }
        __syncthreads();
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
torch::Tensor bert_gemm_forward(
    torch::Tensor input,                  // FP16, [M, K]
    torch::Tensor weight,                 // FP16, [K, N] (pre-transposed)
    c10::optional<torch::Tensor> bias,    // FP16, [N] or null
    bool use_gelu,                        // true for FFN1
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
    dim3 block(128);  // 4 warps per block (matching original kernel)
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    // ---------------- dispatch ----------------
    if (bias_ptr) {
        if (use_gelu) {
            if (output_fp32) {
                bert_gemm_wmma_optimized<true, true, true>
                    <<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
            } else {
                bert_gemm_wmma_optimized<true, true, false>
                    <<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
            }
        } else {
            if (output_fp32) {
                bert_gemm_wmma_optimized<true, false, true>
                    <<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
            } else {
                bert_gemm_wmma_optimized<true, false, false>
                    <<<grid, block>>>(A, B, bias_ptr, C, M, N, K);
            }
        }
    } else {
        if (use_gelu) {
            if (output_fp32) {
                bert_gemm_wmma_optimized<false, true, true>
                    <<<grid, block>>>(A, B, nullptr, C, M, N, K);
            } else {
                bert_gemm_wmma_optimized<false, true, false>
                    <<<grid, block>>>(A, B, nullptr, C, M, N, K);
            }
        } else {
            if (output_fp32) {
                bert_gemm_wmma_optimized<false, false, true>
                    <<<grid, block>>>(A, B, nullptr, C, M, N, K);
            } else {
                bert_gemm_wmma_optimized<false, false, false>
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
    m.def("bert_gemm_forward_a100",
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
