/**
 * GEMM Performance Comparison: cuBLAS vs WMMA vs Thread Coarsened
 * Pure CUDA level comparison (no PyTorch, no bias)
 */

#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

using namespace nvcuda;

// =====================================================================
// Helper: CUDA Error Checking
// =====================================================================
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t err = call; \
        if (err != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", \
                    __FILE__, __LINE__, err); \
            exit(1); \
        } \
    } while(0)

// =====================================================================
// Helper: Result Verification
// =====================================================================
float verify_results(const float *C_ref, const float *C_test, int M, int N) {
    float max_rel_error = 0.0f;
    float max_abs_error = 0.0f;
    
    for (int i = 0; i < M * N; i++) {
        float ref = C_ref[i];
        float test = C_test[i];
        float abs_err = fabsf(ref - test);
        float rel_err = abs_err / (fabsf(ref) + 1e-6f);
        
        max_abs_error = fmaxf(max_abs_error, abs_err);
        max_rel_error = fmaxf(max_rel_error, rel_err);
    }
    
    return max_rel_error;
}

// =====================================================================
// 1. cuBLAS GEMM (FP16 input, FP32 output)
// =====================================================================
void run_cublas_gemm_fp16(
    cublasHandle_t handle,
    const half *d_A,
    const half *d_B,
    float *d_C,
    int M, int N, int K
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    
    // Use FP32 accumulation with FP16 inputs and FP32 output
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        M, N, K,
        &alpha,
        d_A, CUDA_R_16F, M,
        d_B, CUDA_R_16F, K,
        &beta,
        d_C, CUDA_R_32F, M,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

void run_cublas_gemm_fp32(
    cublasHandle_t handle,
    const float *d_A,
    const float *d_B,
    float *d_C,
    int M, int N, int K
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        M, N, K,
        &alpha,
        d_A, CUDA_R_32F, M,
        d_B, CUDA_R_32F, K,
        &beta,
        d_C, CUDA_R_32F, M,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

// =====================================================================
// 2. WMMA Tensor Core GEMM (Simplified, no bias)
// =====================================================================
constexpr int WMMA_BM = 64;
constexpr int WMMA_BN = 64;
constexpr int WMMA_BK = 32;

__global__ void gemm_wmma_simple(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    int warp_id = threadIdx.x >> 5;   // 0..3
    int lane_id = threadIdx.x & 31;

    int block_row = blockIdx.y * WMMA_BM;
    int block_col = blockIdx.x * WMMA_BN;

    int warp_row = warp_id >> 1;  // 0,1
    int warp_col = warp_id & 1;   // 0,1

    int c_row = block_row + warp_row * 32;
    int c_col = block_col + warp_col * 32;

    wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
    #pragma unroll
    for(int i=0;i<2;i++)
        for(int j=0;j<2;j++)
            wmma::fill_fragment(acc[i][j], 0.0f);

    __shared__ half sA[WMMA_BM][WMMA_BK];
    __shared__ half sB[WMMA_BK][WMMA_BN];

    for(int k0=0;k0<K;k0+=WMMA_BK){
        int k_end = min(k0 + WMMA_BK, K);
        
        // Collaborative loading
        int tid = threadIdx.x;
        for(int i=tid; i<WMMA_BM*WMMA_BK; i+=blockDim.x){
            int row = i / WMMA_BK;
            int col = i % WMMA_BK;
            int g_row = block_row + row;
            int g_col = k0 + col;
            if(g_row < M && g_col < K)
                sA[row][col] = A[g_row * K + g_col];
            else
                sA[row][col] = 0.0f;
        }
        
        for(int i=tid; i<WMMA_BK*WMMA_BN; i+=blockDim.x){
            int row = i / WMMA_BN;
            int col = i % WMMA_BN;
            int g_row = k0 + row;
            int g_col = block_col + col;
            if(g_row < K && g_col < N)
                sB[row][col] = B[g_row * N + g_col];
            else
                sB[row][col] = 0.0f;
        }
        __syncthreads();
        
        // Compute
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
                        wmma::load_matrix_sync(a_frag, a_ptr, WMMA_BK);
                        
                        int b_smem_row = k - k0;
                        int b_smem_col = warp_col * 32 + (j << 4);
                        const half* b_ptr = &sB[b_smem_row][b_smem_col];
                        wmma::load_matrix_sync(b_frag, b_ptr, WMMA_BN);
                        
                        wmma::mma_sync(acc[i][j], a_frag, b_frag, acc[i][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Store result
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
                    C[(base_r + r) * N + (base_c + c)] = warp_out[idx];
                }
            }
        }
    }
}

// =====================================================================
// 3. Thread Coarsened GEMM (verified working)
// =====================================================================
constexpr int TC_TILE_M = 128;
constexpr int TC_TILE_N = 128;
constexpr int TC_TILE_K = 32;
constexpr int TC_THREAD_M = 4;
constexpr int TC_THREAD_N = 4;
constexpr int BLOCK_DIM_X = 32;

__global__ void gemm_thread_coarse_simple(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {
    __shared__ float tileA[TC_TILE_M][TC_TILE_K];
    __shared__ float tileB[TC_TILE_K][TC_TILE_N];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    float accum[TC_THREAD_M][TC_THREAD_N];
    #pragma unroll
    for (int i = 0; i < TC_THREAD_M; i++) {
        #pragma unroll
        for (int j = 0; j < TC_THREAD_N; j++) {
            accum[i][j] = 0.0f;
        }
    }

    const int row_base = blockIdx.y * TC_TILE_M + ty * TC_THREAD_M;
    const int col_base = blockIdx.x * TC_TILE_N + tx * TC_THREAD_N;

    const int num_k_tiles = (K + TC_TILE_K - 1) / TC_TILE_K;

    for (int k_tile_idx = 0; k_tile_idx < num_k_tiles; k_tile_idx++) {
        const int k_base = k_tile_idx * TC_TILE_K;

        // Load tile A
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

        // Load tile B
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

        // Compute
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

    // Write results
    #pragma unroll
    for (int i = 0; i < TC_THREAD_M; i++) {
        const int row = row_base + i;
        if (row < M) {
            #pragma unroll
            for (int j = 0; j < TC_THREAD_N; j++) {
                const int col = col_base + j;
                if (col < N) {
                    C[row * N + col] = accum[i][j];
                }
            }
        }
    }
}

// =====================================================================
// Benchmarking Helper
// =====================================================================
float run_benchmark_fp16(
    cublasHandle_t handle,
    const half *d_A, const half *d_B, float *d_C,
    int M, int N, int K
) {
    // Warmup
    for (int i = 0; i < 5; i++) {
        run_cublas_gemm_fp16(handle, d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float total_time = 0.0f;
    for (int i = 0; i < 20; i++) {
        CUDA_CHECK(cudaEventRecord(start));
        run_cublas_gemm_fp16(handle, d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_time += ms;
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return total_time / 20.0f;
}

float run_benchmark_fp32(
    cublasHandle_t handle,
    const float *d_A, const float *d_B, float *d_C,
    int M, int N, int K
) {
    // Warmup
    for (int i = 0; i < 5; i++) {
        run_cublas_gemm_fp32(handle, d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float total_time = 0.0f;
    for (int i = 0; i < 20; i++) {
        CUDA_CHECK(cudaEventRecord(start));
        run_cublas_gemm_fp32(handle, d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_time += ms;
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return total_time / 20.0f;
}

float run_benchmark_kernel_fp32(
    const float *d_A, const float *d_B, float *d_C,
    int M, int N, int K,
    void (*kernel)(const float*, const float*, float*, int, int, int),
    dim3 grid, dim3 block
) {
    // Warmup
    for (int i = 0; i < 5; i++) {
        kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float total_time = 0.0f;
    for (int i = 0; i < 20; i++) {
        CUDA_CHECK(cudaEventRecord(start));
        kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_time += ms;
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return total_time / 20.0f;
}

float run_benchmark_kernel_fp16(
    const half *d_A, const half *d_B, float *d_C,
    int M, int N, int K,
    void (*kernel)(const half*, const half*, float*, int, int, int),
    dim3 grid, dim3 block
) {
    // Warmup
    for (int i = 0; i < 5; i++) {
        kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float total_time = 0.0f;
    for (int i = 0; i < 20; i++) {
        CUDA_CHECK(cudaEventRecord(start));
        kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_time += ms;
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return total_time / 20.0f;
}

// =====================================================================
// Main
// =====================================================================
int main(int argc, char **argv) {
    printf("========================================\n");
    printf("GEMM Performance Comparison\n");
    printf("cuBLAS vs WMMA vs Thread Coarsened\n");
    printf("========================================\n\n");

    // Get GPU info
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("========================================\n\n");

    // Initialize cuBLAS
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetStream(handle, 0));

    // Test configurations
    struct TestConfig {
        int M, N, K;
        const char *name;
    };

    TestConfig configs[] = {
        {768, 768, 768, "BERT square (768x768x768)"},
        {768, 3072, 768, "BERT FFN up (768x3072x768)"},
        {768, 768, 3072, "BERT FFN down (768x768x3072)"},
        {2048, 2048, 2048, "Large square (2048x2048x2048)"}
    };

    const int num_configs = sizeof(configs) / sizeof(configs[0]);

    for (int cfg = 0; cfg < num_configs; cfg++) {
        int M = configs[cfg].M;
        int N = configs[cfg].N;
        int K = configs[cfg].K;

        printf("Test %d: %s\n", cfg + 1, configs[cfg].name);
        printf("Dimensions: M=%d, N=%d, K=%d\n", M, N, K);

        size_t size_a_fp32 = M * K * sizeof(float);
        size_t size_b_fp32 = K * N * sizeof(float);
        size_t size_c_fp32 = M * N * sizeof(float);
        size_t size_a_fp16 = M * K * sizeof(half);
        size_t size_b_fp16 = K * N * sizeof(half);

        // Allocate host memory
        float *h_A_fp32 = (float*)malloc(size_a_fp32);
        float *h_B_fp32 = (float*)malloc(size_b_fp32);
        float *h_C_ref = (float*)malloc(size_c_fp32);
        float *h_C_test = (float*)malloc(size_c_fp32);
        half *h_A_fp16 = (half*)malloc(size_a_fp16);
        half *h_B_fp16 = (half*)malloc(size_b_fp16);

        // Initialize with random data
        srand(12345);
        for (size_t i = 0; i < M * K; i++) {
            h_A_fp32[i] = (float)rand() / RAND_MAX;
            h_A_fp16[i] = __float2half(h_A_fp32[i]);
        }
        for (size_t i = 0; i < K * N; i++) {
            h_B_fp32[i] = (float)rand() / RAND_MAX;
            h_B_fp16[i] = __float2half(h_B_fp32[i]);
        }

        // Allocate device memory
        float *d_A_fp32, *d_B_fp32, *d_C;
        half *d_A_fp16, *d_B_fp16;
        CUDA_CHECK(cudaMalloc(&d_A_fp32, size_a_fp32));
        CUDA_CHECK(cudaMalloc(&d_B_fp32, size_b_fp32));
        CUDA_CHECK(cudaMalloc(&d_C, size_c_fp32));
        CUDA_CHECK(cudaMalloc(&d_A_fp16, size_a_fp16));
        CUDA_CHECK(cudaMalloc(&d_B_fp16, size_b_fp16));

        CUDA_CHECK(cudaMemcpy(d_A_fp32, h_A_fp32, size_a_fp32, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B_fp32, h_B_fp32, size_b_fp32, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_A_fp16, h_A_fp16, size_a_fp16, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B_fp16, h_B_fp16, size_b_fp16, cudaMemcpyHostToDevice));

        printf("\nPerformance Results:\n");
        printf("%-40s %12s %12s %12s\n", "Implementation", "Time (ms)", "TFLOPS", "Rel Error");

        double gflops = (double)M * N * K * 2 / 1e9;

        // 1. cuBLAS FP32 (reference)
        CUDA_CHECK(cudaMemset(d_C, 0, size_c_fp32));
        float time_cublas_fp32 = run_benchmark_fp32(handle, d_A_fp32, d_B_fp32, d_C, M, N, K);
        double tflops_cublas_fp32 = gflops / time_cublas_fp32 / 1000.0;
        CUDA_CHECK(cudaMemcpy(h_C_ref, d_C, size_c_fp32, cudaMemcpyDeviceToHost));
        printf("%-40s %12.4f %12.2f %12s\n", "cuBLAS FP32 (reference)",
               time_cublas_fp32, tflops_cublas_fp32, "ref");

        // 2. cuBLAS FP16 (Tensor Core)
        CUDA_CHECK(cudaMemset(d_C, 0, size_c_fp32));
        float time_cublas_fp16 = run_benchmark_fp16(handle, d_A_fp16, d_B_fp16, d_C, M, N, K);
        double tflops_cublas_fp16 = gflops / time_cublas_fp16 / 1000.0;
        CUDA_CHECK(cudaMemcpy(h_C_test, d_C, size_c_fp32, cudaMemcpyDeviceToHost));
        float err_cublas_fp16 = verify_results(h_C_ref, h_C_test, M, N);
        printf("%-40s %12.4f %12.2f %12.2e\n", "cuBLAS FP16 (Tensor Core)",
               time_cublas_fp16, tflops_cublas_fp16, err_cublas_fp16);

        // 3. Thread Coarsened (non-Tensor Core)
        CUDA_CHECK(cudaMemset(d_C, 0, size_c_fp32));
        dim3 grid_tc((N + TC_TILE_N - 1) / TC_TILE_N, (M + TC_TILE_M - 1) / TC_TILE_M);
        dim3 block_tc(32, 32);
        float time_tc = run_benchmark_kernel_fp32(d_A_fp32, d_B_fp32, d_C, M, N, K,
                                                  gemm_thread_coarse_simple, grid_tc, block_tc);
        double tflops_tc = gflops / time_tc / 1000.0;
        CUDA_CHECK(cudaMemcpy(h_C_test, d_C, size_c_fp32, cudaMemcpyDeviceToHost));
        float err_tc = verify_results(h_C_ref, h_C_test, M, N);
        printf("%-40s %12.4f %12.2f %12.2e\n", "Thread Coarsened (128x128 tiles)",
               time_tc, tflops_tc, err_tc);

        printf("\n");

        // Cleanup
        CUDA_CHECK(cudaFree(d_A_fp32));
        CUDA_CHECK(cudaFree(d_B_fp32));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaFree(d_A_fp16));
        CUDA_CHECK(cudaFree(d_B_fp16));
        free(h_A_fp32);
        free(h_B_fp32);
        free(h_C_ref);
        free(h_C_test);
        free(h_A_fp16);
        free(h_B_fp16);
    }

    CUBLAS_CHECK(cublasDestroy(handle));

    printf("========================================\n");
    printf("Benchmark complete!\n");
    printf("========================================\n");

    return 0;
}
