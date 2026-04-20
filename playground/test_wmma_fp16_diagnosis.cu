/**
 * Simple FP16 WMMA diagnostic test
 * Verify FP16 WMMA works correctly
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cstdio>
#include <cstdlib>

#include <mma.h>
#include <cuda_fp16.h>

using namespace nvcuda::wmma;

// Configuration
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;  // FP16 uses K=16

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
// Simple FP16 WMMA kernel
// =====================================================================
__global__ void simple_fp16_wmma_kernel(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    // Only first warp does work
    if (blockIdx.x > 0 || threadIdx.y > 0) return;

    // FP16 WMMA Fragments
    fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, half, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, float> acc_frag;

    fill_fragment(acc_frag, 0.0f);

    // Load and compute
    for (int k = 0; k < K; k += WMMA_K) {
        load_matrix_sync(a_frag, A + k, K);
        load_matrix_sync(b_frag, B + k * N, N);
        mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    // Store result
    store_matrix_sync(C, acc_frag, N, mem_row_major);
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
// Main
// =====================================================================
int main(int argc, char** argv) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n\n", prop.major, prop.minor);

    // Test: 16x16x16 matrix multiply
    const int M = 16, N = 16, K = 16;

    printf("Test: %dx%dx%d FP16 WMMA GEMM\n", M, N, K);

    // Allocate host memory
    float *h_A_float, *h_B_float, *h_C_gpu, *h_C_cpu;
    half *h_A_half, *h_B_half;
    cudaMallocHost(&h_A_float, M * K * sizeof(float));
    cudaMallocHost(&h_B_float, K * N * sizeof(float));
    cudaMallocHost(&h_A_half, M * K * sizeof(half));
    cudaMallocHost(&h_B_half, K * N * sizeof(half));
    cudaMallocHost(&h_C_gpu, M * N * sizeof(float));
    cudaMallocHost(&h_C_cpu, M * N * sizeof(float));

    // Initialize with known values (all ones)
    printf("Initializing matrices with all ones...\n");
    for (int i = 0; i < M * K; i++) h_A_float[i] = 1.0f;
    for (int i = 0; i < K * N; i++) h_B_float[i] = 1.0f;

    // Convert to half
    for (int i = 0; i < M * K; i++) h_A_half[i] = __float2half(h_A_float[i]);
    for (int i = 0; i < K * N; i++) h_B_half[i] = __float2half(h_B_float[i]);

    // CPU reference (with float input)
    for (int i = 0; i < M * N; i++) h_C_cpu[i] = 0.0f;
    cpu_gemm(h_A_float, h_B_float, h_C_cpu, M, N, K);

    printf("CPU reference: first few values = ");
    for (int i = 0; i < 8; i++) printf("%.1f ", h_C_cpu[i]);
    printf("\n");

    // Allocate device memory
    half *d_A, *d_B;
    float *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A_half, M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B_half, K * N * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));

    // Run kernel
    printf("\nRunning FP16 WMMA kernel...\n");
    simple_fp16_wmma_kernel<<<1, dim3(32, 1)>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaMemcpy(h_C_gpu, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    printf("GPU result:   first few values = ");
    for (int i = 0; i < 8; i++) printf("%.1f ", h_C_gpu[i]);
    printf("\n");

    // Verify
    float max_diff = 0.0f;
    int max_idx = -1;
    for (int i = 0; i < M * N; i++) {
        float diff = fabsf(h_C_gpu[i] - h_C_cpu[i]);
        if (diff > max_diff) {
            max_diff = diff;
            max_idx = i;
        }
    }

    printf("\nMax difference: %.6f at index %d\n", max_diff, max_idx);
    if (max_idx >= 0) {
        printf("  GPU value: %.6f, CPU value: %.6f\n",
               h_C_gpu[max_idx], h_C_cpu[max_idx]);
    }

    // FP16 should have reasonable precision
    bool pass = max_diff < 1.0f;
    printf("\nResult: %s\n", pass ? "PASS" : "FAIL");

    // Cleanup
    cudaFreeHost(h_A_float);
    cudaFreeHost(h_B_float);
    cudaFreeHost(h_A_half);
    cudaFreeHost(h_B_half);
    cudaFreeHost(h_C_gpu);
    cudaFreeHost(h_C_cpu);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return pass ? 0 : 1;
}
