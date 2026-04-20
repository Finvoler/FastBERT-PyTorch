/**
 * Detailed WMMA TF32 diagnostic test
 * Tests each component step by step
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cstdio>
#include <cstdlib>

#include <mma.h>

using namespace nvcuda::wmma;

// Configuration
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 8;  // TF32 requires K=8

// Error checking
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// =====================================================================
// Kernel 1: Simplest possible - single fragment, no shared memory
// =====================================================================
__global__ void simple_wmma_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    // Only first warp does work
    if (blockIdx.x > 0 || threadIdx.y > 0) return;

    // Fragments
    fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> a_frag;
    fragment<matrix_b, 16, 16, 8, precision::tf32, col_major> b_frag;
    fragment<accumulator, 16, 16, 8, float> acc_frag;

    fill_fragment(acc_frag, 0.0f);

    // Load and compute for one K tile
    for (int k = 0; k < K; k += WMMA_K) {
        load_matrix_sync(a_frag, A + k, K);
        load_matrix_sync(b_frag, B + k * N, N);

        // CRITICAL: Convert FP32 to TF32 for Tensor Core
        #pragma unroll
        for (int t = 0; t < a_frag.num_elements; t++) {
            a_frag.x[t] = __float_to_tf32(a_frag.x[t]);
        }
        #pragma unroll
        for (int t = 0; t < b_frag.num_elements; t++) {
            b_frag.x[t] = __float_to_tf32(b_frag.x[t]);
        }

        mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    // Store result
    store_matrix_sync(C, acc_frag, N, mem_row_major);
}

// =====================================================================
// Kernel 2: With shared memory
// =====================================================================
__global__ void shared_mem_wmma_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    // Shared memory (16x8 and 8x16 tiles)
    __shared__ float shmem_A[16][8 + 1];
    __shared__ float shmem_B[8][16 + 1];

    // Load first K tile (8 columns)
    for (int i = threadIdx.x; i < 16 * 8; i += 32) {
        int row = i / 8;
        int col = i % 8;
        shmem_A[row][col] = A[row * K + col];
    }

    for (int i = threadIdx.x; i < 8 * 16; i += 32) {
        int row = i / 16;
        int col = i % 16;
        shmem_B[row][col] = B[row * N + col];
    }

    __syncthreads();

    // Fragments
    fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> a_frag;
    fragment<matrix_b, 16, 16, 8, precision::tf32, col_major> b_frag;
    fragment<accumulator, 16, 16, 8, float> acc_frag;

    fill_fragment(acc_frag, 0.0f);

    // Load from shared memory
    load_matrix_sync(a_frag, shmem_A[0], 8 + 1);
    load_matrix_sync(b_frag, shmem_B[0], 16 + 1);
    mma_sync(acc_frag, a_frag, b_frag, acc_frag);

    // Store to shared memory first
    __shared__ float shmem_C[16][16 + 1];
    float* C_ptr = &shmem_C[0][0];
    store_matrix_sync(C_ptr, acc_frag, 16 + 1, mem_row_major);

    __syncthreads();

    // Write out to global memory
    for (int i = threadIdx.x; i < 16 * 16; i += 32) {
        int row = i / 16;
        int col = i % 16;
        C[row * N + col] = shmem_C[row][col];
    }
}

// =====================================================================
// Reference CPU GEMM
// =====================================================================
void cpu_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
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
// Verification
// =====================================================================
bool verify(const float* C_gpu, const float* C_cpu, int M, int N, const char* name) {
    float max_diff = 0.0f;
    float max_rel = 0.0f;
    int max_idx = -1;

    for (int i = 0; i < M * N; i++) {
        float diff = fabsf(C_gpu[i] - C_cpu[i]);
        float ref = fabsf(C_cpu[i]) + 1e-10f;
        float rel = diff / ref;

        if (diff > max_diff) {
            max_diff = diff;
            max_rel = rel;
            max_idx = i;
        }
    }

    printf("%s: max_diff=%.6f, max_rel=%.6f", name, max_diff, max_rel);
    if (max_idx >= 0) {
        int row = max_idx / N;
        int col = max_idx % N;
        printf(" at [%d,%d] (gpu=%.6f, cpu=%.6f)",
               row, col, C_gpu[max_idx], C_cpu[max_idx]);
    }
    printf("\n");

    // TF32 has ~10 bits of mantissa vs 23 for FP32
    // Expect roughly 2^-10 to 2^-12 precision
    return max_diff < 0.1f && max_rel < 0.01f;
}

// =====================================================================
// Main
// =====================================================================
int main(int argc, char** argv) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n\n", prop.major, prop.minor);

    if (prop.major < 8) {
        printf("ERROR: TF32 requires sm_80+\n");
        return 1;
    }

    // Test: 16x16x16 matrix multiply
    const int M = 16, N = 16, K = 16;

    printf("Test: %dx%dx%d GEMM\n", M, N, K);

    // Allocate host memory
    float *h_A, *h_B, *h_C_simple, *h_C_shared, *h_C_cpu;
    cudaMallocHost(&h_A, M * K * sizeof(float));
    cudaMallocHost(&h_B, K * N * sizeof(float));
    cudaMallocHost(&h_C_simple, M * N * sizeof(float));
    cudaMallocHost(&h_C_shared, M * N * sizeof(float));
    cudaMallocHost(&h_C_cpu, M * N * sizeof(float));

    // Initialize with known values
    printf("\nInitializing matrices...\n");
    for (int i = 0; i < M * K; i++) h_A[i] = 1.0f;  // All ones
    for (int i = 0; i < K * N; i++) h_B[i] = 1.0f;  // All ones

    // Expected result: all 16s (1*1 summed 16 times)
    for (int i = 0; i < M * N; i++) h_C_cpu[i] = 0.0f;
    cpu_gemm(h_A, h_B, h_C_cpu, M, N, K);

    printf("CPU reference: first few values = ");
    for (int i = 0; i < 8; i++) printf("%.1f ", h_C_cpu[i]);
    printf("\n");

    // Allocate device memory
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice));

    // Test 1: Simple kernel
    printf("\n--- Test 1: Simple WMMA kernel ---\n");
    cudaMemset(d_C, 0, M * N * sizeof(float));
    simple_wmma_kernel<<<1, dim3(32, 1)>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaMemcpy(h_C_simple, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    printf("GPU result:   first few values = ");
    for (int i = 0; i < 8; i++) printf("%.1f ", h_C_simple[i]);
    printf("\n");

    bool pass1 = verify(h_C_simple, h_C_cpu, M, N, "Simple kernel");
    printf("Result: %s\n", pass1 ? "PASS" : "FAIL");

    // Test 2: Shared memory kernel
    printf("\n--- Test 2: Shared memory WMMA kernel ---\n");
    cudaMemset(d_C, 0, M * N * sizeof(float));
    shared_mem_wmma_kernel<<<1, dim3(32, 1)>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaMemcpy(h_C_shared, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    printf("GPU result:   first few values = ");
    for (int i = 0; i < 8; i++) printf("%.1f ", h_C_shared[i]);
    printf("\n");

    bool pass2 = verify(h_C_shared, h_C_cpu, M, N, "Shared mem kernel");
    printf("Result: %s\n", pass2 ? "PASS" : "FAIL");

    // Cleanup
    cudaFreeHost(h_A);
    cudaFreeHost(h_B);
    cudaFreeHost(h_C_simple);
    cudaFreeHost(h_C_shared);
    cudaFreeHost(h_C_cpu);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    printf("\n=== Summary ===\n");
    printf("Simple kernel: %s\n", pass1 ? "PASS" : "FAIL");
    printf("Shared memory: %s\n", pass2 ? "PASS" : "FAIL");

    return (pass1 && pass2) ? 0 : 1;
}
