NVCC = nvcc

FLAGS_A100 = -O3 -arch=sm_80 -Xptxas -v -lineinfo
FLAGS_SIMPLE = -O3 -arch=sm_80 -Xptxas -v -lineinfo -lcublas
FLAGS_INFO = -O3 -arch=sm_80

gemm_a100_simple: gemm_a100_simple.cu
	$(NVCC) $(FLAGS_SIMPLE) -o gemm_a100_simple gemm_a100_simple.cu

gemm_a100_thread_coarse: gemm_a100_thread_coarse.cu
	$(NVCC) $(FLAGS_A100) -o gemm_a100_thread_coarse gemm_a100_thread_coarse.cu

gemm_a100_double_buffer: gemm_a100_double_buffer.cu
	$(NVCC) $(FLAGS_A100) -o gemm_a100_double_buffer gemm_a100_double_buffer.cu

gpu_device_info: gpu_device_info.cu
	$(NVCC) $(FLAGS_INFO) -o gpu_device_info gpu_device_info.cu

%: %.cu
	$(NVCC) $(FLAGS) -o $@ $<

clean:
	rm -f $(TARGETS)

.PHONY: all clean
