/**
 * GPU Device Information Query Tool
 * 查询并显示 GPU 硬件属性
 */

#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <string>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// =====================================================================
// 辅助函数：格式化输出
// =====================================================================
void print_separator() {
    printf("========================================\n");
}

void print_section(const char* title) {
    printf("\n--- %s ---\n", title);
}

void print_property(const char* name, const char* value) {
    printf("%-50s %s\n", name, value);
}

void print_property_int(const char* name, int value, const char* unit = "") {
    printf("%-50s %d %s\n", name, value, unit);
}

void print_property_size_t(const char* name, size_t value, const char* unit) {
    printf("%-50s %zu %s\n", name, value, unit);
}

void print_property_float(const char* name, float value, const char* unit = "") {
    printf("%-50s %.2f %s\n", name, value, unit);
}

// =====================================================================
// 主函数
// =====================================================================
int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));

    if (device_count == 0) {
        printf("No CUDA devices found!\n");
        return 1;
    }

    printf("Found %d CUDA device(s)\n", device_count);

    // 查询设备 0 的属性
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    print_separator();
    printf("GPU Device Information\n");
    print_separator();

    // 基本信息部分
    print_section("基本信息 (Basic Info)");
    print_property("GPU Name", prop.name);
    print_property("Compute Capability", 
                  (std::to_string(prop.major) + "." + std::to_string(prop.minor)).c_str());
    print_property("Compute Mode (SM Version)", 
                  (std::string("sm_") + std::to_string(prop.major) + std::to_string(prop.minor)).c_str());
    print_property_int("Total GPUs", device_count);
    print_property_int("Device ID", 0);

    // 核心信息部分
    print_section("核心配置 (Core Configuration)");
    print_property_int("SM Count (multiProcessorCount)", prop.multiProcessorCount, "个");
    print_property_int("CUDA Cores per SM", prop.multiProcessorCount > 0 ? 
                      (int)(prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor / 32) : 0, "个");
    print_property_int("Total CUDA Cores", 
                      (int)(prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor / 32), "个");
    print_property_int("Warp Size", prop.warpSize, "threads");
    print_property_int("Max Threads per SM (maxThreadsPerMultiProcessor)", 
                      prop.maxThreadsPerMultiProcessor, "threads");
    print_property_int("Max Threads per Block (maxThreadsPerBlock)", 
                      prop.maxThreadsPerBlock, "threads");
    print_property_int("Max Thread Dimensions", 
                      (int)prop.maxThreadsDim[0], (std::string(", ") + std::to_string(prop.maxThreadsDim[1]) + 
                      ", " + std::to_string(prop.maxThreadsDim[2])).c_str());
    print_property_int("Max Block Dimensions", 
                      (int)prop.maxGridSize[0], (std::string(", ") + std::to_string(prop.maxGridSize[1]) + 
                      ", " + std::to_string(prop.maxGridSize[2])).c_str());
    print_property_int("Max Blocks per SM (maxBlocksPerMultiProcessor)", 
                      prop.maxBlocksPerMultiProcessor, "blocks");

    // 内存资源部分
    print_section("内存资源 (Memory Resources)");
    print_property_size_t("Total Global Memory", prop.totalGlobalMem, "bytes");
    print_property_size_t("  (in MB)", prop.totalGlobalMem / (1024 * 1024), "MB");
    print_property_size_t("Shared Memory per Block (sharedMemPerBlock)", 
                         prop.sharedMemPerBlock, "bytes");
    print_property_size_t("  (in KB)", prop.sharedMemPerBlock / 1024, "KB");
    print_property_size_t("Shared Memory per SM (sharedMemPerMultiprocessor)", 
                         prop.sharedMemPerMultiprocessor, "bytes");
    print_property_size_t("  (in KB)", prop.sharedMemPerMultiprocessor / 1024, "KB");
    print_property_size_t("Constant Memory per Block", prop.totalConstMem, "bytes");
    print_property_size_t("  (in KB)", prop.totalConstMem / 1024, "KB");
    print_property_int("Max Registers per Block (regsPerBlock)", prop.regsPerBlock);
    print_property_int("Max Registers per SM (regsPerMultiprocessor)", 
                      prop.regsPerMultiprocessor);
    print_property_size_t("L2 Cache Size", prop.l2CacheSize, "bytes");
    print_property_size_t("  (in KB)", prop.l2CacheSize / 1024, "KB");

    // L1 Cache 和 Shared Memory 配置
    print_section("缓存配置 (Cache Configuration)");
    print_property_size_t("L1 Cache Size (per SM)", 
                         prop.sharedMemPerMultiprocessor, "bytes");
    print_property("L1/Shared Memory Config", 
                  prop.sharedMemPerMultiprocessor > 0 ? "Configurable" : "Fixed");
    print_property("Texture Alignment", 
                  (std::to_string(prop.textureAlignment) + " bytes").c_str());

    // 时钟频率
    print_section("时钟频率 (Clock Frequency)");
    print_property_int("Clock Rate", prop.clockRate / 1000, "kHz");
    print_property_float("  (in MHz)", prop.clockRate / 1000000.0f, "MHz");
    print_property_int("Memory Clock Rate", prop.memoryClockRate / 1000, "kHz");
    print_property_float("  (in MHz)", prop.memoryClockRate / 1000000.0f, "MHz");
    print_property_int("Memory Bus Width", prop.memoryBusWidth, "bits");
    print_property_float("Memory Bandwidth", 
                       (float)prop.memoryClockRate * prop.memoryBusWidth / 1000000.0f / 8.0f, "GB/s");

    // 多处理器能力
    print_section("多处理器能力 (Multiprocessor Capabilities)");
    print_property_int("Concurrent Kernels", prop.concurrentKernels ? 1 : 0);
    print_property_int("Async Engines Count", prop.asyncEngineCount);
    print_property_int("ECC Enabled", prop.ECCEnabled ? 1 : 0);
    print_property_int("Integrated", prop.integrated ? 1 : 0);
    print_property_int("Can Map Host Memory", prop.canMapHostMemory ? 1 : 0);
    print_property_int("Unified Addressing", prop.unifiedAddressing ? 1 : 0);

    // 计算能力特性
    print_section("计算能力特性 (Compute Capabilities)");
    print_property("Compute Mode", 
                  prop.computeMode == cudaComputeModeDefault ? "Default" :
                  prop.computeMode == cudaComputeModeExclusive ? "Exclusive" :
                  prop.computeMode == cudaComputeModeProhibited ? "Prohibited" :
                  "Exclusive Process");
    print_property_int("Major Version", prop.major);
    print_property_int("Minor Version", prop.minor);
    print_property_int("TCC Driver", prop.tccDriver ? 1 : 0);

    // 其他特性
    print_section("其他特性 (Other Features)");
    print_property_int("Warp Scheduler Count", 
                      prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / 32));
    print_property_int("Concurrent Copy/Kernel Execution", 
                      prop.deviceOverlap ? 1 : 0);
    print_property_int("Kernel Execution Timeout Enabled", 
                      prop.kernelExecTimeoutEnabled ? 1 : 0);
    print_property("PCI Bus ID", 
                  (std::string("Bus ") + std::to_string(prop.pciBusID) + 
                  ", Device " + std::to_string(prop.pciDeviceID) + 
                  ", Domain " + std::to_string(prop.pciDomainID)).c_str());
    print_property("PCI Device ID", 
                  (std::to_string(prop.pciDeviceID)).c_str());

    // 重要总结
    print_section("重要参数总结 (Key Parameters Summary)");
    printf("A100 关键参数:\n");
    printf("  - SM 数量:                     %d\n", prop.multiProcessorCount);
    printf("  - 每个 SM 最大 Block 数:       %d\n", prop.maxBlocksPerMultiProcessor);
    printf("  - 每个 Block 最大线程数:       %d\n", prop.maxThreadsPerBlock);
    printf("  - 每个 SM 最大线程数:         %d\n", prop.maxThreadsPerMultiProcessor);
    printf("  - Shared Memory (per Block):    %zu bytes (%.1f KB)\n", 
           prop.sharedMemPerBlock, prop.sharedMemPerBlock / 1024.0f);
    printf("  - Shared Memory (per SM):       %zu bytes (%.1f KB)\n", 
           prop.sharedMemPerMultiprocessor, prop.sharedMemPerMultiprocessor / 1024.0f);
    printf("  - Warp Size:                   %d\n", prop.warpSize);
    printf("  - Registers (per Block):       %d\n", prop.regsPerBlock);
    printf("  - Registers (per SM):          %d\n", prop.regsPerMultiprocessor);
    printf("  - L2 Cache:                   %zu bytes (%.1f KB)\n", 
           prop.l2CacheSize, prop.l2CacheSize / 1024.0f);
    printf("  - Compute Capability:           %d.%d (sm_%d%d)\n", 
           prop.major, prop.minor, prop.major, prop.minor);

    print_separator();
    printf("GPU Device Information Complete!\n");
    print_separator();

    return 0;
}
