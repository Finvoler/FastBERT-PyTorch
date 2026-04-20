/**
 * Fixed GEMM with Thread Coarsening + Register Tiling (V3)
 * More robust boundary handling
 */

#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define BERT_HIDDEN_SIZE 768
#define BERT_MAX_SEQ_LEN 512
#define BERT_INTERMEDIATE_SIZE 3072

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
// Simple Baseline (for comparison)
// =====================================================================
__global__ void gemm_kernel_baseline(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {
    const int TILE = 32;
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
        int a_row = row;
        int a_col = t * TILE + tx;
        if (a_row < M && a_col < K) {
            tileA[ty][tx] = A[a_row * K + a_col];
        } else {
            tileA[ty][tx] = 0.0f;
        }

        // Load tile B
        int b_row = t * TILE + ty;
        int b_col = col;
        if (b_row < K && b_col < N) {
            tileB[ty][tx] = B[b_row * N + b_col];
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

// tile size for data matrix
#define TILE_M 128
#define TILE_K 32   // aligned with warp
#define TILE_N 128

// In thread coarse, each thread handle multiply elements in C
#define THREAD_M 4 // 128^2 elements in tile / 32^2 threads = 4^2 elem per thread
#define THREAD_N 4

// block size in threads layout
#define BLOCK_DIM_X 32
#define BLOCK_DIM_Y 32

// =====================================================================
// Thread Coarsened 4x4
// =====================================================================
__global__ void gemm_kernel_coarsened_4x4(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {
    // Shared memory
    __shared__ float tileA[TILE_M][TILE_K];  // [128][32]
    __shared__ float tileB[TILE_K][TILE_N];  // [32][128]

    // Thread position
    const int tx = threadIdx.x;  // 0-31
    const int ty = threadIdx.y;  // 0-31

    // Register accumulator
    float accum[THREAD_M][THREAD_N];
    #pragma unroll
    for (int i = 0; i < THREAD_M; i++) {
        #pragma unroll
        for (int j = 0; j < THREAD_N; j++) {
            accum[i][j] = 0.0f;
        }
    }

    
    // Base position in output matrix
    // Block offset + thread coarse offset
    const int row_base = blockIdx.y * TILE_M + ty * THREAD_M;
    const int col_base = blockIdx.x * TILE_N + tx * THREAD_N;

    // Number of K tiles
    const int num_k_tiles = (K + TILE_K - 1) / TILE_K;

    // ====================================================================
    // Main K loop
    // ====================================================================
    for (int k_tile_idx = 0; k_tile_idx < num_k_tiles; k_tile_idx++) {
        const int k_base = k_tile_idx * TILE_K;

        // ============================================================
        // Load tile A
        // ============================================================
        #pragma unroll
        for (int i = 0; i < THREAD_M; i++) {
            const int row = row_base + i;
            const int k = k_base + tx;
            // each warp load one row of tile A at once
            // a warp put continious THREAD_M rows totally
            if (row < M && k < K) {
                tileA[ty * THREAD_M + i][tx] = A[row * K + k];
            } else {
                tileA[ty * THREAD_M + i][tx] = 0.0f;
            }
        }

        // ============================================================
        // Load tile B
        // ============================================================
        // Each warp loads one row contiguously
        const int k_row = k_base + ty;  // Row this warp loads
        #pragma unroll
        for (int j = 0; j < THREAD_N; j++) {
            const int col = blockIdx.x * TILE_N + BLOCK_DIM_X * j + tx;

            if (k_row < K && col < N) {
                tileB[ty][BLOCK_DIM_X * j + tx] = B[k_row * N + col];
            } else {
                tileB[ty][BLOCK_DIM_X * j + tx] = 0.0f;
            }
        }

        __syncthreads();

        // Compute phase
        #pragma unroll
        for (int k = 0; k < TILE_K; k++) {
            #pragma unroll
            for (int i = 0; i < THREAD_M; i++) {
                float a_val = tileA[ty * THREAD_M + i][k];
                #pragma unroll
                for (int j = 0; j < THREAD_N; j++) {
                    accum[i][j] += a_val * tileB[k][tx * THREAD_N + j];
                }
            }
        }

        __syncthreads();
    }

    // ====================================================================
    // Write results to global memory
    // ====================================================================
    #pragma unroll
    for (int i = 0; i < THREAD_M; i++) {
        const int row = row_base + i;
        if (row < M) {
            #pragma unroll
            for (int j = 0; j < THREAD_N; j++) {
                const int col = col_base + j;
                if (col < N) {
                    C[row * N + col] = accum[i][j];
                }
            }
        }
    }
}

// =====================================================================
// Helpers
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

float verify_results(const float *C_ref, const float *C_test, int M, int N) {
    float max_rel_error = 0.0f;
    float max_abs_error = 0.0f;
    
    for (int i = 0; i < M * N; i++) {
        float ref = C_ref[i];
        float test = C_test[i];
        float abs_err = fabsf(ref - test);
        
        // Check for NaN or Inf
        if (!isfinite(test)) {
            fprintf(stderr, "Error: Found non-finite value at index %d: %f (ref=%f)\n", i, test, ref);
            return 1e10;
        }
        
        float rel_err = abs_err / (fabsf(ref) + 1e-6f);
        max_abs_error = fmaxf(max_abs_error, abs_err);
        max_rel_error = fmaxf(max_rel_error, rel_err);
    }
    
    if (max_rel_error > 1e-3) {
        fprintf(stderr, "Max absolute error: %e\n", max_abs_error);
    }
    
    return max_rel_error;
}

void run_benchmark(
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
    double gflops = (double)M * N * K * 2 / 1e9;
    double tflops = gflops / avg_time / 1000.0;
    printf("%-40s: %8.4f ms  (%8.2f TFLOPS)\n", name, avg_time, tflops);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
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
    printf("Fixed GEMM Benchmark (V3)\n");
    printf("========================================\n\n");

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("========================================\n\n");

    for (int cfg = 0; cfg < num_configs; cfg++) {
        int M = configs[cfg].M;
        int N = configs[cfg].N;
        int K = configs[cfg].K;

        printf("Test %d: %s\n", cfg + 1, configs[cfg].name);
        printf("Dimensions: M=%d, N=%d, K=%d\n", M, N, K);

        size_t size_a = M * K * sizeof(float);
        size_t size_b = K * N * sizeof(float);
        size_t size_c = M * N * sizeof(float);

        float *h_A = (float*)malloc(size_a);
        float *h_B = (float*)malloc(size_b);
        float *h_C_ref = (float*)malloc(size_c);
        float *h_C_test = (float*)malloc(size_c);

        srand(12345);
        for (size_t i = 0; i < M * K; i++) h_A[i] = (float)rand() / RAND_MAX;
        for (size_t i = 0; i < K * N; i++) h_B[i] = (float)rand() / RAND_MAX;

        // Always compute CPU reference for verification
        if (M * N * K <= 200 * 1024 * 1024) {
            printf("Computing CPU reference... ");
            fflush(stdout);
            gemm_cpu_reference(h_A, h_B, h_C_ref, M, N, K);
            printf("done\n");
        } else {
            printf("Matrix too large, skipping CPU reference\n");
            // Use baseline kernel as reference for large matrices
            const int TILE = 32;
            float *d_A_temp, *d_B_temp, *d_C_temp;
            CUDA_CHECK(cudaMalloc(&d_A_temp, size_a));
            CUDA_CHECK(cudaMalloc(&d_B_temp, size_b));
            CUDA_CHECK(cudaMalloc(&d_C_temp, size_c));
            CUDA_CHECK(cudaMemcpy(d_A_temp, h_A, size_a, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_B_temp, h_B, size_b, cudaMemcpyHostToDevice));
            
            dim3 grid_temp((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
            dim3 block_temp(TILE, TILE);
            gemm_kernel_baseline<<<grid_temp, block_temp>>>(d_A_temp, d_B_temp, d_C_temp, M, N, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            
            CUDA_CHECK(cudaMemcpy(h_C_ref, d_C_temp, size_c, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(d_A_temp));
            CUDA_CHECK(cudaFree(d_B_temp));
            CUDA_CHECK(cudaFree(d_C_temp));
        }

        float *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, size_a));
        CUDA_CHECK(cudaMalloc(&d_B, size_b));
        CUDA_CHECK(cudaMalloc(&d_C, size_c));

        CUDA_CHECK(cudaMemcpy(d_A, h_A, size_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, size_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_C, 0, size_c));

        const int BLOCK_M = 128;
        const int BLOCK_N = 128;
        
        // Baseline
        dim3 grid_baseline((N + 31) / 32, (M + 31) / 32);
        dim3 block_baseline(32, 32);

        // Coarsened 4x4 v3
        dim3 grid_coarsened((N + BLOCK_N - 1) / BLOCK_N, (M + BLOCK_M - 1) / BLOCK_M);
        dim3 block_coarsened(32, 32);

        printf("Kernel performance:\n");

        run_benchmark("  Baseline (32x32 tiles)",
                      gemm_kernel_baseline,
                      d_A, d_B, d_C, M, N, K,
                      grid_baseline, block_baseline);

        run_benchmark("  Thread Coarsened 4x4 V3 (128x128 blocks)",
                      gemm_kernel_coarsened_4x4,
                      d_A, d_B, d_C, M, N, K,
                      grid_coarsened, block_coarsened);

        CUDA_CHECK(cudaMemcpy(h_C_test, d_C, size_c, cudaMemcpyDeviceToHost));
        float rel_error = verify_results(h_C_ref, h_C_test, M, N);
        printf("  Max relative error: %.6g\n", rel_error);

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        free(h_A);
        free(h_B);
        free(h_C_ref);
        free(h_C_test);

        printf("\n");
    }

    printf("========================================\n");
    printf("Benchmark complete!\n");
    printf("========================================\n");

    return 0;
}
