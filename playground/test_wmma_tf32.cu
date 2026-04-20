/**
 * Pure CUDA WMMA TF32 Test
 * Debug file for fixing WMMA compilation issues
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cstdio>

// WMMA header
#include <mma.h>

using namespace nvcuda::wmma;

// =====================================================================
// Configuration
// =====================================================================
// IMPORTANT: TF32 WMMA uses K=8 (not 16) due to TF32's larger storage format
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 8;   // K=8 for TF32 (vs K=16 for FP16/FP32)

// =====================================================================
// WMMA TF32 Test Kernel
// =====================================================================
__global__ void test_wmma_tf32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    // WMMA Fragments - TF32 (K=8 is required for TF32)
    fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> a_frag;
    fragment<matrix_b, 16, 16, 8, precision::tf32, col_major> b_frag;
    fragment<accumulator, 16, 16, 8, float> acc_frag;

    // Initialize accumulator
    fill_fragment(acc_frag, 0.0f);

    // Load fragments from global memory (simplified for testing)
    // Simple computation - just one iteration for testing
    load_matrix_sync(a_frag, A, K);
    load_matrix_sync(b_frag, B, N);
    mma_sync(acc_frag, a_frag, b_frag, acc_frag);

    // Store to global memory - using correct layout parameter
    store_matrix_sync(C, acc_frag, N, mem_row_major);
}

// =====================================================================
// Host verification
// =====================================================================
void verify_result(float* C, int M, int N) {
    bool correct = true;
    for (int i = 0; i < M * N; i++) {
        if (fabs(C[i]) > 1e-5) {
            correct = false;
            break;
        }
    }
    if (correct) {
        printf("Verification: PASSED\n");
    } else {
        printf("Verification: FAILED\n");
    }
}

// =====================================================================
// Main
// =====================================================================
int main(int argc, char** argv) {
    // Get device properties
    int device = 0;
    cudaGetDevice(&device);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);

    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("SM count: %d\n", prop.multiProcessorCount);

    // Check for TF32 support
    if (prop.major < 8) {
        printf("ERROR: TF32 requires Ampere (sm_80) or later\n");
        return 1;
    }
    printf("TF32 support: YES\n");

    // Test dimensions
    int M = 64, N = 64, K = 64;

    // Allocate host memory
    float *h_A, *h_B, *h_C;
    cudaMallocHost(&h_A, M * K * sizeof(float));
    cudaMallocHost(&h_B, K * N * sizeof(float));
    cudaMallocHost(&h_C, M * N * sizeof(float));

    // Initialize with simple values
    for (int i = 0; i < M * K; i++) h_A[i] = 1.0f;
    for (int i = 0; i < K * N; i++) h_B[i] = 1.0f;
    for (int i = 0; i < M * N; i++) h_C[i] = 0.0f;

    // Allocate device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));

    // Copy to device
    cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, M * N * sizeof(float), cudaMemcpyHostToDevice);

    // Launch kernel
    printf("\nLaunching kernel...\n");
    dim3 block(32, 2);  // 64 threads = 2 warps
    dim3 grid(1, 1);

    test_wmma_tf32_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    // Copy back
    cudaMemcpy(h_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    // Verify
    verify_result(h_C, M, N);

    // Cleanup
    cudaFreeHost(h_A);
    cudaFreeHost(h_B);
    cudaFreeHost(h_C);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    printf("\nTest completed!\n");
    return 0;
}
