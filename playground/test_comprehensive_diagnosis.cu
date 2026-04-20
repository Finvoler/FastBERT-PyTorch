/**
 * Comprehensive diagnostic test for bias + GELU implementation
 * Tests each component separately to identify error sources
 */

#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdlib.h>
#include <cuda_fp16.h>
#include <string.h>

// Kernel configuration
#define TC_TILE_M 64
#define TC_TILE_N 64
#define TC_TILE_K 32
#define TC_THREAD_M 2
#define TC_THREAD_N 2
#define BLOCK_DIM_X 32
#define BLOCK_DIM_Y 32

__host__ __device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

template <bool UseBias, bool UseGelu, bool OutputFP32>
__global__ void gemm_thread_coarse(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    void* __restrict__ C,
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

    // Load bias to registers
    float bias_vals[TC_THREAD_N] = {0.0f, 0.0f};
    if constexpr (UseBias) {
        #pragma unroll
        for (int j = 0; j < TC_THREAD_N; j++) {
            int col = col_base + j;
            bias_vals[j] = (col < N && bias != nullptr) ? bias[col] : 0.0f;
        }
    }

    const int num_k_tiles = (K + TC_TILE_K - 1) / TC_TILE_K;

    for (int k_tile_idx = 0; k_tile_idx < num_k_tiles; k_tile_idx++) {
        const int k_base = k_tile_idx * TC_TILE_K;

        // Load tileA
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

        // Load tileB
        const int k_row = k_base + ty;
        const int elements_per_thread = (TC_TILE_N + BLOCK_DIM_X - 1) / BLOCK_DIM_X;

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

    // Write results with bias and GELU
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
                        v = gelu(v);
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

// Explicit instantiations
template __global__ void gemm_thread_coarse<false, false, true>(const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<true, false, true>(const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<false, true, true>(const float*, const float*, const float*, void*, int, int, int);
template __global__ void gemm_thread_coarse<true, true, true>(const float*, const float*, const float*, void*, int, int, int);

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

// CPU: Add bias and GELU
void cpu_add_bias_gelu(const float* input, const float* bias, float* output, int M, int N, bool add_bias, bool apply_gelu) {
    for (int i = 0; i < M * N; i++) {
        float v = input[i];
        if (add_bias) {
            v += bias[i % N];
        }
        if (apply_gelu) {
            v = gelu(v);
        }
        output[i] = v;
    }
}

// Compare with detailed statistics
void compare_results(const char* test_name, const float* ref, const float* test, int M, int N, bool print_details) {
    float max_abs_error = 0.0f;
    float max_rel_error = 0.0f;
    int max_err_idx = 0;
    int near_zero_count = 0;
    int large_count = 0;
    int nonfinite_count = 0;

    for (int i = 0; i < M * N; i++) {
        if (!isfinite(test[i])) {
            nonfinite_count++;
            continue;
        }

        float ref_val = ref[i];
        float test_val = test[i];

        float abs_err = fabsf(ref_val - test_val);
        float denom = fmaxf(fabsf(ref_val), fabsf(test_val)) + 1e-6f;
        float rel_err = abs_err / denom;

        max_abs_error = fmaxf(max_abs_error, abs_err);

        if (rel_err > max_rel_error) {
            max_rel_error = rel_err;
            max_err_idx = i;
        }

        // Count near-zero values
        if (fabsf(ref_val) < 0.01f) near_zero_count++;
        if (fabsf(ref_val) > 10.0f) large_count++;
    }

    printf("  %s:\n", test_name);
    printf("    max_abs_error: %.6e\n", max_abs_error);
    printf("    max_rel_error: %.6e\n", max_rel_error);
    printf("    near_zero values (<0.01): %d (%.1f%%)\n", near_zero_count, 100.0f * near_zero_count / (M * N));
    printf("    large values (>10.0): %d (%.1f%%)\n", large_count, 100.0f * large_count / (M * N));
    if (nonfinite_count > 0) {
        printf("    WARNING: %d non-finite values!\n", nonfinite_count);
    }

    if (print_details && max_err_idx < M * N) {
        int row = max_err_idx / N;
        int col = max_err_idx % N;
        printf("    max error at [%d, %d]: ref=%.6f, test=%.6f, abs=%.6e, rel=%.6e\n",
               row, col, ref[max_err_idx], test[max_err_idx],
               fabsf(ref[max_err_idx] - test[max_err_idx]), max_rel_error);
    }

    // Print first 10 elements for debugging
    if (print_details) {
        printf("    First 10 elements:\n");
        printf("      Ref: ");
        for (int i = 0; i < 10 && i < M * N; i++) printf("%.4f ", ref[i]);
        printf("\n");
        printf("      Test: ");
        for (int i = 0; i < 10 && i < M * N; i++) printf("%.4f ", test[i]);
        printf("\n");
    }
}

// Test different data patterns
void init_data(float* A, float* B, float* bias, int M, int N, int K, const char* pattern) {
    if (strcmp(pattern, "ones") == 0) {
        for (size_t i = 0; i < M * K; i++) A[i] = 1.0f;
        for (size_t i = 0; i < K * N; i++) B[i] = 1.0f;
        for (size_t i = 0; i < N; i++) bias[i] = 0.0f;
    } else if (strcmp(pattern, "small") == 0) {
        for (size_t i = 0; i < M * K; i++) A[i] = (float)rand() / RAND_MAX * 0.1f;
        for (size_t i = 0; i < K * N; i++) B[i] = (float)rand() / RAND_MAX * 0.1f;
        for (size_t i = 0; i < N; i++) bias[i] = (float)rand() / RAND_MAX * 0.01f;
    } else {  // random
        for (size_t i = 0; i < M * K; i++) A[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        for (size_t i = 0; i < K * N; i++) B[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        for (size_t i = 0; i < N; i++) bias[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    }
}

// Run a single test configuration
void run_test(int M, int N, int K, const char* pattern, bool print_details) {
    size_t size_a = M * K * sizeof(float);
    size_t size_b = K * N * sizeof(float);
    size_t size_bias = N * sizeof(float);
    size_t size_c = M * N * sizeof(float);

    float *h_A = (float*)malloc(size_a);
    float *h_B = (float*)malloc(size_b);
    float *h_bias = (float*)malloc(size_bias);
    float *h_ref = (float*)malloc(size_c);
    float *h_test = (float*)malloc(size_c);

    init_data(h_A, h_B, h_bias, M, N, K, pattern);

    float *d_A, *d_B, *d_bias, *d_test;
    CUDA_CHECK(cudaMalloc(&d_A, size_a));
    CUDA_CHECK(cudaMalloc(&d_B, size_b));
    CUDA_CHECK(cudaMalloc(&d_bias, size_bias));
    CUDA_CHECK(cudaMalloc(&d_test, size_c));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias, size_bias, cudaMemcpyHostToDevice));

    // cuBLAS reference
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    float *d_cublas;
    CUDA_CHECK(cudaMalloc(&d_cublas, size_c));
    CUDA_CHECK(cudaMemset(d_cublas, 0, size_c));

    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                             d_B, N, d_A, K, &beta, d_cublas, N));

    float *h_cublas = (float*)malloc(size_c);
    CUDA_CHECK(cudaMemcpy(h_cublas, d_cublas, size_c, cudaMemcpyDeviceToHost));

    dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 grid((N + TC_TILE_N - 1) / TC_TILE_N, (M + TC_TILE_M - 1) / TC_TILE_M);

    // Test 1: GEMM only
    printf("\n--- Test 1: GEMM only (no bias, no GELU) ---\n");
    CUDA_CHECK(cudaMemset(d_test, 0, size_c));
    gemm_thread_coarse<false, false, true><<<grid, block>>>(d_A, d_B, nullptr, d_test, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_test, d_test, size_c, cudaMemcpyDeviceToHost));
    cpu_add_bias_gelu(h_cublas, h_bias, h_ref, M, N, false, false);
    compare_results("GEMM only", h_ref, h_test, M, N, print_details);

    // Test 2: GEMM + bias
    printf("\n--- Test 2: GEMM + bias (no GELU) ---\n");
    CUDA_CHECK(cudaMemset(d_test, 0, size_c));
    gemm_thread_coarse<true, false, true><<<grid, block>>>(d_A, d_B, d_bias, d_test, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_test, d_test, size_c, cudaMemcpyDeviceToHost));
    cpu_add_bias_gelu(h_cublas, h_bias, h_ref, M, N, true, false);
    compare_results("GEMM + bias", h_ref, h_test, M, N, print_details);

    // Test 3: GEMM + GELU
    printf("\n--- Test 3: GEMM + GELU (no bias) ---\n");
    CUDA_CHECK(cudaMemset(d_test, 0, size_c));
    gemm_thread_coarse<false, true, true><<<grid, block>>>(d_A, d_B, nullptr, d_test, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_test, d_test, size_c, cudaMemcpyDeviceToHost));
    cpu_add_bias_gelu(h_cublas, h_bias, h_ref, M, N, false, true);
    compare_results("GEMM + GELU", h_ref, h_test, M, N, print_details);

    // Test 4: GEMM + bias + GELU
    printf("\n--- Test 4: GEMM + bias + GELU (full) ---\n");
    CUDA_CHECK(cudaMemset(d_test, 0, size_c));
    gemm_thread_coarse<true, true, true><<<grid, block>>>(d_A, d_B, d_bias, d_test, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_test, d_test, size_c, cudaMemcpyDeviceToHost));
    cpu_add_bias_gelu(h_cublas, h_bias, h_ref, M, N, true, true);
    compare_results("Full pipeline", h_ref, h_test, M, N, print_details);

    // Cleanup
    cublasDestroy(handle);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_test));
    CUDA_CHECK(cudaFree(d_cublas));
    free(h_A);
    free(h_B);
    free(h_bias);
    free(h_ref);
    free(h_test);
    free(h_cublas);
}

int main() {
    srand(12345);

    printf("========================================\n");
    printf("Comprehensive Diagnostic Test\n");
    printf("Tests each component separately\n");
    printf("========================================\n");

    // Test 1: Small size with different patterns
    printf("\n============================================================\n");
    printf("Test Group 1: Size 64x64x64 with different data patterns\n");
    printf("============================================================\n");

    printf("\nPattern: 'ones' (no numerical issues)\n");
    run_test(64, 64, 64, "ones", false);

    printf("\nPattern: 'small' (small values, test precision)\n");
    run_test(64, 64, 64, "small", true);

    printf("\nPattern: 'random' (typical use case)\n");
    run_test(64, 64, 64, "random", false);

    // Test 2: Different sizes with random data
    printf("\n============================================================\n");
    printf("Test Group 2: Different matrix sizes (random data)\n");
    printf("============================================================\n");

    printf("\nSize: 32x32x32 (single block)\n");
    run_test(32, 32, 32, "random", true);

    printf("\nSize: 66x66x66 (irregular boundary)\n");
    run_test(66, 66, 66, "random", false);

    printf("\nSize: 128x128x128 (multiple blocks)\n");
    run_test(128, 128, 128, "random", false);

    printf("\nSize: 256x256x256 (larger test)\n");
    run_test(256, 256, 256, "random", false);

    // Test 3: BERT-specific dimensions
    printf("\n============================================================\n");
    printf("Test Group 3: BERT-specific dimensions\n");
    printf("============================================================\n");

    printf("\nSize: 768x768x768 (BERT hidden)\n");
    run_test(768, 768, 768, "random", false);

    printf("\n============================================================\n");
    printf("Diagnostic testing complete!\n");
    printf("============================================================\n");

    return 0;
}
