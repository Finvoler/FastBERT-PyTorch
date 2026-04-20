/**
 * Simple GEMM Benchmark with cuBLAS
 * Test non-tensor-core tiled GEMM implementations
 */

#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

// BERT configuration
#define BERT_HIDDEN_SIZE 768
#define BERT_MAX_SEQ_LEN 512
#define BERT_INTERMEDIATE_SIZE 3072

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
// CPU Reference
// =====================================================================
void gemm_cpu_reference(const float *A, const float *B, float *C, int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[m * K + k] * B[k * N + n];
            }
            C[m * N + n] = sum;
        }
    }
}

// =====================================================================
// Simple Tiled GEMM - Naive implementation
// =====================================================================
__global__ void gemm_kernel_naive(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {
    const int TILE = 16;

    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float sum = 0.0f;
    int num_tiles = (K + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; t++) {
        // Load tile A
        if (row < M && t * TILE + tx < K) {
            tileA[ty][tx] = A[row * K + t * TILE + tx];
        } else {
            tileA[ty][tx] = 0.0f;
        }

        // Load tile B
        if (t * TILE + ty < K && col < N) {
            tileB[ty][tx] = B[(t * TILE + ty) * N + col];
        } else {
            tileB[ty][tx] = 0.0f;
        }

        __syncthreads();

        // Compute
        for (int k = 0; k < TILE; k++) {
            sum += tileA[ty][k] * tileB[k][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// =====================================================================
// Benchmark function
// =====================================================================
float run_benchmark_kernel(
    const char *name,
    void (*kernel)(const float*, const float*, float*, int, int, int),
    const float *d_A, const float *d_B, float *d_C,
    int M, int N, int K,
    dim3 gridDim, dim3 blockDim,
    int warmup = 5, int iterations = 20
) {
    // Warmup
    for (int i = 0; i < warmup; i++) {
        kernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float total_time = 0.0f;
    for (int i = 0; i < iterations; i++) {
        CUDA_CHECK(cudaEventRecord(start));
        kernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_time += ms;
    }

    float avg_time = total_time / iterations;

    // Calculate metrics
    double gflops = (double)M * N * K * 2 / 1e9;
    double tflops = gflops / avg_time / 1000.0;

    printf("%-30s: %8.4f ms  (%8.2f TFLOPS)\n", name, avg_time, tflops);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return avg_time;
}

float run_benchmark_cublas(
    cublasHandle_t handle,
    const float *d_A, const float *d_B, float *d_C,
    int M, int N, int K,
    const float alpha, const float beta,
    int warmup = 5, int iterations = 20
) {
    // Warmup
    for (int i = 0; i < warmup; i++) {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                               N, M, K, &alpha, d_B, N, d_A, K,
                               &beta, d_C, N));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float total_time = 0.0f;
    for (int i = 0; i < iterations; i++) {
        CUDA_CHECK(cudaEventRecord(start));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                               N, M, K, &alpha, d_B, N, d_A, K,
                               &beta, d_C, N));
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_time += ms;
    }

    float avg_time = total_time / iterations;

    // Calculate metrics
    double gflops = (double)M * N * K * 2 / 1e9;
    double tflops = gflops / avg_time / 1000.0;

    printf("%-30s: %8.4f ms  (%8.2f TFLOPS)\n", "cuBLAS SGEMM", avg_time, tflops);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return avg_time;
}

float verify_results(const float *C_ref, const float *C_test, int M, int N) {
    float max_rel_error = 0.0f;

    for (int i = 0; i < M * N; i++) {
        float ref = C_ref[i];
        float test = C_test[i];
        float abs_err = fabsf(ref - test);
        float rel_err = abs_err / (fabsf(ref) + 1e-6f);
        max_rel_error = fmaxf(max_rel_error, rel_err);
    }

    return max_rel_error;
}

// =====================================================================
// Main
// =====================================================================
int main(int argc, char **argv) {
    struct TestConfig {
        int M, N, K;
        const char *name;
    };

    TestConfig configs[] = {
        {BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE, "BERT square (768x768x768)"},
        {BERT_MAX_SEQ_LEN, BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE, "BERT seq x hidden (512x768x768)"},
        {128, BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE, "BERT batch x hidden (128x768x768)"},
        {BERT_HIDDEN_SIZE, BERT_INTERMEDIATE_SIZE, BERT_HIDDEN_SIZE, "BERT FFN up (768x3072x768)"},
        {BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE, BERT_INTERMEDIATE_SIZE, "BERT FFN down (768x768x3072)"},
        {2048, 2048, 2048, "Large square (2048x2048x2048)"}
    };

    const int num_configs = sizeof(configs) / sizeof(configs[0]);

    printf("========================================\n");
    printf("Non-Tensor Core GEMM Benchmark\n");
    printf("========================================\n\n");

    // Print GPU info
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("========================================\n\n");

    // Initialize cuBLAS
    cublasHandle_t cublas_handle;
    CUBLAS_CHECK(cublasCreate(&cublas_handle));

    for (int cfg = 0; cfg < num_configs; cfg++) {
        int M = configs[cfg].M;
        int N = configs[cfg].N;
        int K = configs[cfg].K;

        printf("Test %d: %s\n", cfg + 1, configs[cfg].name);
        printf("Dimensions: M=%d, N=%d, K=%d\n", M, N, K);

        size_t size_a = M * K * sizeof(float);
        size_t size_b = K * N * sizeof(float);
        size_t size_c = M * N * sizeof(float);

        // Allocate host memory
        float *h_A = (float*)malloc(size_a);
        float *h_B = (float*)malloc(size_b);
        float *h_C_ref = (float*)malloc(size_c);
        float *h_C_test = (float*)malloc(size_c);

        // Initialize with random data
        srand(12345);
        for (size_t i = 0; i < M * K; i++) h_A[i] = (float)rand() / RAND_MAX;
        for (size_t i = 0; i < K * N; i++) h_B[i] = (float)rand() / RAND_MAX;

        // Compute CPU reference
        if (M * N * K <= 100 * 1024 * 1024) {
            printf("Computing CPU reference... ");
            fflush(stdout);
            gemm_cpu_reference(h_A, h_B, h_C_ref, M, N, K);
            printf("done\n");
        } else {
            printf("Using cuBLAS as reference for large size\n");
        }

        // Allocate device memory
        float *d_A, *d_B, *d_C_kernel, *d_C_cublas;
        CUDA_CHECK(cudaMalloc(&d_A, size_a));
        CUDA_CHECK(cudaMalloc(&d_B, size_b));
        CUDA_CHECK(cudaMalloc(&d_C_kernel, size_c));
        CUDA_CHECK(cudaMalloc(&d_C_cublas, size_c));

        CUDA_CHECK(cudaMemcpy(d_A, h_A, size_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, size_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_C_kernel, 0, size_c));
        CUDA_CHECK(cudaMemset(d_C_cublas, 0, size_c));

        // Configure kernel
        const int TILE = 16;
        dim3 grid_naive((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
        dim3 block_naive(TILE, TILE);

        // Run benchmarks
        printf("Kernel performance:\n");

        run_benchmark_kernel("  Naive Tiled (16x16)",
                          gemm_kernel_naive,
                          d_A, d_B, d_C_kernel, M, N, K,
                          grid_naive, block_naive);

        // Verify naive kernel against CPU
        CUDA_CHECK(cudaMemcpy(h_C_test, d_C_kernel, size_c, cudaMemcpyDeviceToHost));
        float rel_error = verify_results(h_C_ref, h_C_test, M, N);
        printf("  Naive kernel max relative error: %.6g\n", rel_error);

        // Run cuBLAS (use as reference for large sizes)
        const float alpha = 1.0f;
        const float beta = 0.0f;
        run_benchmark_cublas(cublas_handle, d_A, d_B, d_C_cublas, M, N, K, alpha, beta);

        // Compare with cuBLAS
        if (M * N * K <= 100 * 1024 * 1024) {
            CUDA_CHECK(cudaMemcpy(h_C_test, d_C_cublas, size_c, cudaMemcpyDeviceToHost));
            float cublas_error = verify_results(h_C_ref, h_C_test, M, N);
            printf("  cuBLAS max relative error: %.6g\n", cublas_error);
        }

        // Cleanup
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C_kernel));
        CUDA_CHECK(cudaFree(d_C_cublas));
        free(h_A);
        free(h_B);
        free(h_C_ref);
        free(h_C_test);

        printf("\n");
    }

    CUBLAS_CHECK(cublasDestroy(cublas_handle));

    printf("========================================\n");
    printf("Benchmark complete!\n");
    printf("========================================\n");

    return 0;
}
