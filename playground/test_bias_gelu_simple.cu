/**
 * Test bias and GELU functionality using cuBLAS reference
 */

#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdlib.h>
#include <cuda_fp16.h>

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

        // Load tileB - FIXED VERSION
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
template __global__ void gemm_thread_coarse<true, true, true>(
    const float*, const float*, const float*, void*, int, int, int);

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

// CPU: Add bias and GELU to cuBLAS result
void cpu_add_bias_gelu(const float* gemm_result, const float* bias, float* output, int M, int N) {
    for (int i = 0; i < M * N; i++) {
        float v = gemm_result[i] + bias[i % N];
        output[i] = gelu(v);
    }
}

int main() {
    const int M = 128;
    const int N = 128;
    const int K = 128;

    printf("========================================\n");
    printf("Bias + GELU Functionality Test\n");
    printf("Dimensions: %dx%dx%d\n", M, N, K);
    printf("========================================\n\n");

    // Allocate host memory
    size_t size_a = M * K * sizeof(float);
    size_t size_b = K * N * sizeof(float);
    size_t size_bias = N * sizeof(float);
    size_t size_c = M * N * sizeof(float);

    float *h_A = (float*)malloc(size_a);
    float *h_B = (float*)malloc(size_b);
    float *h_bias = (float*)malloc(size_bias);
    float *h_C_ref = (float*)malloc(size_c);  // cuBLAS + bias + GELU
    float *h_C_test = (float*)malloc(size_c); // Our kernel
    float *h_cublas = (float*)malloc(size_c); // cuBLAS only

    // Initialize with random values
    srand(12345);
    for (size_t i = 0; i < M * K; i++) h_A[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    for (size_t i = 0; i < K * N; i++) h_B[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    for (size_t i = 0; i < N; i++) h_bias[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;

    // Allocate device memory
    float *d_A, *d_B, *d_bias, *d_C_test, *d_cublas;
    CUDA_CHECK(cudaMalloc(&d_A, size_a));
    CUDA_CHECK(cudaMalloc(&d_B, size_b));
    CUDA_CHECK(cudaMalloc(&d_bias, size_bias));
    CUDA_CHECK(cudaMalloc(&d_C_test, size_c));
    CUDA_CHECK(cudaMalloc(&d_cublas, size_c));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias, size_bias, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C_test, 0, size_c));
    CUDA_CHECK(cudaMemset(d_cublas, 0, size_c));

    // ========================================
    // Compute reference with cuBLAS
    // ========================================
    printf("Computing cuBLAS reference... ");
    fflush(stdout);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    CUBLAS_CHECK(cublasSgemm(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K, &alpha,
        d_B, N,  // [K, N]
        d_A, K,  // [M, K]
        &beta,
        d_cublas, N  // [M, N]
    ));

    CUDA_CHECK(cudaMemcpy(h_cublas, d_cublas, size_c, cudaMemcpyDeviceToHost));

    // Add bias and GELU on CPU
    cpu_add_bias_gelu(h_cublas, h_bias, h_C_ref, M, N);

    printf("done\n");

    // ========================================
    // Launch our kernel
    // ========================================
    dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 grid((N + TC_TILE_N - 1) / TC_TILE_N, (M + TC_TILE_M - 1) / TC_TILE_M);

    printf("Launching kernel (with bias + GELU)...\n");
    gemm_thread_coarse<true, true, true><<<grid, block>>>(
        d_A, d_B, d_bias, d_C_test, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Kernel execution complete\n\n");

    // Copy results back
    CUDA_CHECK(cudaMemcpy(h_C_test, d_C_test, size_c, cudaMemcpyDeviceToHost));

    // Compare results
    printf("Comparing results:\n");
    float max_rel_error = 0.0f;
    float max_abs_error = 0.0f;
    int error_count = 0;

    for (int i = 0; i < M * N; i++) {
        float ref = h_C_ref[i];
        float test = h_C_test[i];

        if (!isfinite(test)) {
            fprintf(stderr, "ERROR: Non-finite value at index %d: %f (ref=%f)\n", i, test, ref);
            error_count++;
        }

        float abs_err = fabsf(ref - test);
        float rel_err = abs_err / (fabsf(ref) + 1e-6f);

        max_abs_error = fmaxf(max_abs_error, abs_err);
        max_rel_error = fmaxf(max_rel_error, rel_err);
    }

    printf("  Max absolute error: %.6e\n", max_abs_error);
    printf("  Max relative error: %.6e\n", max_rel_error);

    if (max_rel_error < 5e-3 && error_count == 0) {
        printf("\n✓ TEST PASSED! Bias and GELU are working correctly.\n");
    } else {
        printf("\n✗ TEST FAILED! Max relative error > 5e-3 or found non-finite values.\n");
    }

    // Cleanup
    cublasDestroy(handle);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_C_test));
    CUDA_CHECK(cudaFree(d_cublas));
    free(h_A);
    free(h_B);
    free(h_bias);
    free(h_C_ref);
    free(h_C_test);
    free(h_cublas);

    printf("\n========================================\n");
    return 0;
}
