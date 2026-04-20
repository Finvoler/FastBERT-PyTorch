# Operator Benchmark Framework

A flexible framework for benchmarking custom CUDA operators against PyTorch reference implementations.

## Features

- **Configurable Input/Output Sizes**: Parameter sweep support for testing multiple configurations
- **Operator Comparison**: Compare custom operators with PyTorch reference
- **Hardware Monitoring**: Real-time GPU utilization, memory, temperature, and power tracking
- **Throughput Metrics**: Automatic computation of FLOPS, bandwidth, and samples/sec
- **Statistical Analysis**: Multiple measurements with warmup, compute mean/std/median
- **Nsight Systems Support**: Easy integration for detailed profiling

## Installation

```bash
# Install dependencies
pip install nvidia-ml-py

# Optional: For visualization
pip install matplotlib pandas
```

## Quick Start

### Basic Usage

```python
from benchmark.operator_benchmark import OperatorBenchmark, BenchmarkConfig
import torch

# Configure benchmark
config = BenchmarkConfig(
    num_iters=50,           # Number of measurement iterations
    warmup_iters=10,        # Warmup iterations
    enable_hardware_monitor=True
)

# Create benchmark instance
bench = OperatorBenchmark(config)

# Define your operators
def my_custom_op(A, B):
    # Your custom implementation
    return custom_gemm(A, B)

def torch_reference(A, B):
    return torch.bmm(A, B)

# Create inputs
A = torch.randn(16, 128, 768, device='cuda')
B = torch.randn(16, 768, 3072, device='cuda')

# Run benchmark
result = bench.benchmark(
    op_fn=my_custom_op,
    op_name="MyCustomGEMM",
    inputs=(A, B),
    config={'batch': 16, 'm': 128, 'n': 3072, 'k': 768},
    reference_fn=torch_reference
)

# Print results
bench.print_summary()
bench.save_results()
```

### Parameter Sweep

```python
# Define input generator
def create_inputs(config):
    batch, m, n, k = config['batch'], config['m'], config['n'], config['k']
    A = torch.randn(batch, m, k, device='cuda')
    B = torch.randn(batch, k, n, device='cuda')
    return (A, B)

# Define parameter grid
param_grid = {
    'batch': [1, 4, 8, 16, 32],
    'm': [128, 256, 512],
    'n': [3072],
    'k': [768]
}

# Run sweep
results = bench.sweep(
    op_fn=my_custom_op,
    op_name="MyGEMM",
    input_generator=create_inputs,
    param_grid=param_grid,
    reference_fn=torch_reference
)
```

## Configuration Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `name` | str | "operator" | Benchmark name |
| `num_iters` | int | 30 | Measurement iterations |
| `warmup_iters` | int | 5 | Warmup iterations |
| `num_repeats` | int | 1 | Number of times to repeat full benchmark |
| `enable_hardware_monitor` | bool | True | Enable GPU monitoring |
| `hardware_sample_interval_ms` | int | 10 | Hardware sampling interval |
| `output_dir` | str | None | Output directory for results |
| `save_results` | bool | True | Save results to JSON |
| `verbose` | bool | True | Print detailed output |

## Running Examples

```bash
# Run all examples
cd /home/stutorche/bert
python -m benchmark.operator_benchmark.run_benchmark

# Run specific example
python -m benchmark.operator_benchmark.run_benchmark --example gemm

# Specify output directory
python -m benchmark.operator_benchmark.run_benchmark -o results/my_benchmark

# Disable hardware monitoring
python -m benchmark.operator_benchmark.run_benchmark --no-hw-monitor
```

## Using with Nsight Systems

```bash
# Profile your benchmark with nsys
nsys profile --trace=cuda,nvtx -o report \
    python -m benchmark.operator_benchmark.run_benchmark --example custom

# View the report
nsys-ui report report.nsys-rep
# or
nsys stats report.nsys-rep
```

## Results Format

Results are saved as JSON with the following structure:

```json
{
  "device_info": {
    "name": "NVIDIA GeForce RTX 3090",
    "compute_capability": "8.6",
    "total_memory_mb": 24576
  },
  "config": { ... },
  "results": [
    {
      "operator_name": "MyGEMM",
      "config": {"batch": 16, "m": 128, "n": 3072, "k": 768},
      "mean_time": 0.001234,
      "std_time": 0.000056,
      "min_time": 0.001180,
      "max_time": 0.001350,
      "median_time": 0.001225,
      "throughput": {
        "gflops": 1234.56,
        "elements_per_sec": 123456789,
        "bandwidth_gb_per_sec": 123.45
      },
      "peak_memory_mb": 456.78,
      "hardware_stats": {
        "gpu_utilization": {"mean": 85.5, "max": 95.0},
        "memory_used_mb": {"mean": 1234.5, "max": 1300.0},
        "temperature": {"mean": 72.0, "max": 78.0},
        "power_draw_mw": {"mean": 250.0, "max": 280.0}
      }
    }
  ]
}
```

## Integrating Your Custom Operators

### Thread-Coarsened BERT Operator

```python
from custom_bert.layers import BertIntermediateThreadCoarse
from benchmark.operator_benchmark import OperatorBenchmark

# Load and setup
custom_layer = BertIntermediateThreadCoarse(original_intermediate).cuda()
custom_layer.eval()

def custom_op(x):
    return custom_layer(x)

def reference_op(x):
    return original_intermediate.dense(x)

# Benchmark
bench = OperatorBenchmark()
bench.benchmark(
    op_fn=custom_op,
    op_name="BertIntermediateThreadCoarse",
    inputs=(x,),
    config={'batch': 16, 'seq_len': 128, 'm': 2048, 'n': 3072, 'k': 768},
    reference_fn=reference_op
)
```

### WMMA Tensor Core Operator

```python
from custom_bert.layers import BertIntermediateWMMAGelu

custom_layer = BertIntermediateWMMAGelu(original_dense).cuda()
custom_layer.eval()

# ... same benchmark pattern
```

## Hardware Metrics

When `enable_hardware_monitor=True`, the following metrics are collected:

- **GPU Utilization**: Core utilization percentage
- **Memory Usage**: Allocated and peak memory
- **Temperature**: GPU temperature in Celsius
- **Power Draw**: Power consumption in Watts
- **Clock Speeds**: SM and memory clock frequencies
- **PCIe Throughput**: Host-to-device transfer rate

*Note: Requires `nvidia-ml-py` package*

## Throughput Calculations

The framework automatically computes throughput based on your config:

- **GFLOPS**: `2 * m * n * k * batch / time`
- **Elements/sec**: `m * n * batch / time`
- **Bandwidth (GB/s)**: Effective memory bandwidth utilization
- **Samples/sec**: For batched operations

Ensure your config includes `m`, `n`, `k` for matrix operations.
