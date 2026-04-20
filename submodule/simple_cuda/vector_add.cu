#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

// CUDA kernel for vector addition
__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// C++ interface function
torch::Tensor vector_add_cuda(torch::Tensor a, torch::Tensor b) {
    // Check input tensors
    TORCH_CHECK(a.device().is_cuda(), "Input tensor a must be on CUDA device");
    TORCH_CHECK(b.device().is_cuda(), "Input tensor b must be on CUDA device");
    TORCH_CHECK(a.sizes() == b.sizes(), "Input tensors must have the same shape");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32, "Input tensors must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "Input tensors must be float32");
    
    // Create output tensor
    auto c = torch::zeros_like(a);
    
    // Get tensor dimensions
    int n = a.numel();
    
    // Setup CUDA launch parameters
    const int threads_per_block = 256;
    const int blocks_per_grid = (n + threads_per_block - 1) / threads_per_block;
    
    // Launch kernel
    vector_add_kernel<<<blocks_per_grid, threads_per_block>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        n
    );
    
    // Check for CUDA errors
    cudaError_t error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "CUDA kernel failed: ", cudaGetErrorString(error));
    
    return c;
}

// PyBind11 bindings
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vector_add_cuda", &vector_add_cuda, "Vector addition on CUDA (CUDA)");
}
