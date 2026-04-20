#!/usr/bin/env python3
"""
Core operator benchmark framework.

Provides flexible benchmarking for custom operators vs reference implementations.
"""

import time
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from pathlib import Path
import torch

from .hardware_monitor import HardwareMonitor, HardwareStats, get_device_info


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""
    # Operator identification
    name: str = "operator"
    operator_type: str = "custom"  # custom, torch, or both

    # Measurement settings
    num_iters: int = 30
    warmup_iters: int = 5
    num_repeats: int = 1  # Run entire benchmark multiple times

    # Hardware monitoring
    enable_hardware_monitor: bool = True
    hardware_sample_interval_ms: int = 10

    # Output settings
    output_dir: Optional[str] = None
    save_results: bool = True
    verbose: bool = True

    # Nsight Systems support
    enable_nsys: bool = False
    nsys_args: str = "--trace=cuda,nvtx -o benchmark_report"


@dataclass
class OperatorResult:
    """Result from benchmarking a single operator configuration."""
    # Configuration info
    operator_name: str
    config: Dict[str, Any]

    # Timing metrics (seconds)
    mean_time: float
    std_time: float
    min_time: float
    max_time: float
    median_time: float

    # Raw times for all iterations
    raw_times: List[float] = field(default_factory=list)

    # Hardware statistics
    hardware_stats: Optional[HardwareStats] = None

    # Throughput metrics
    throughput: Dict[str, float] = field(default_factory=dict)

    # Memory
    peak_memory_mb: float = 0.0

    # Correctness (if reference provided)
    correctness_error: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = asdict(self)
        # Remove hardware_stats as it needs special handling
        if self.hardware_stats is not None:
            result['hardware_stats'] = asdict(self.hardware_stats)
        return result


@dataclass
class ComparisonResult:
    """Result from comparing two operators."""
    custom_result: OperatorResult
    reference_result: OperatorResult

    # Speedup
    speedup: float
    speedup_std: float

    # Performance improvement
    time_diff_ms: float
    improvement_pct: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'custom_result': self.custom_result.to_dict(),
            'reference_result': self.reference_result.to_dict(),
            'speedup': self.speedup,
            'speedup_std': self.speedup_std,
            'time_diff_ms': self.time_diff_ms,
            'improvement_pct': self.improvement_pct
        }


class OperatorBenchmark:
    """Benchmark framework for comparing operators.

    Supports:
    - Single operator benchmarking
    - Comparison between custom and reference operators
    - Parameter sweep across multiple configurations
    - Hardware monitoring during execution
    - Multiple measurement repeats
    """

    def __init__(self, config: Optional[BenchmarkConfig] = None):
        """Initialize the benchmark framework.

        Args:
            config: Benchmark configuration
        """
        self.config = config or BenchmarkConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize hardware monitor
        if self.config.enable_hardware_monitor:
            self.hw_monitor = HardwareMonitor(
                device_id=0,
                sample_interval_ms=self.config.hardware_sample_interval_ms
            )
            if not self.hw_monitor.available:
                print("Warning: Hardware monitor not available")
                self.config.enable_hardware_monitor = False
        else:
            self.hw_monitor = None

        # Get device info
        self.device_info = get_device_info()

        # Results storage
        self.results: List[Union[OperatorResult, ComparisonResult]] = []

    def _measure_operator(
        self,
        op_fn: Callable,
        inputs: Tuple[Any, ...],
        num_iters: int,
        warmup_iters: int,
        synchronize: bool = True
    ) -> Tuple[List[float], Optional[HardwareStats], float]:
        """Measure operator execution time.

        Args:
            op_fn: Operator function to benchmark
            inputs: Input arguments (will be passed as op_fn(*inputs))
            num_iters: Number of measurement iterations
            warmup_iters: Number of warmup iterations
            synchronize: Whether to synchronize CUDA before timing

        Returns:
            Tuple of (list of times, hardware stats, peak memory MB)
        """
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = op_fn(*inputs)

        if synchronize and torch.cuda.is_available():
            torch.cuda.synchronize()

        # Reset memory stats
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        # Start hardware monitoring
        hw_stats = None
        if self.config.enable_hardware_monitor and self.hw_monitor is not None:
            self.hw_monitor.start()

        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(num_iters):
                if synchronize and torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()
                _ = op_fn(*inputs)
                if synchronize and torch.cuda.is_available():
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)

        # Stop hardware monitoring
        if self.config.enable_hardware_monitor and self.hw_monitor is not None:
            snapshots = self.hw_monitor.stop()
            if snapshots:
                hw_stats = self.hw_monitor.compute_stats(snapshots)

        # Get peak memory
        peak_memory = 0.0
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / 1024**2

        return times, hw_stats, peak_memory

    def _compute_throughput(
        self,
        times: List[float],
        config: Dict[str, Any]
    ) -> Dict[str, float]:
        """Compute throughput metrics based on configuration.

        Args:
            times: List of execution times
            config: Configuration dict with size info (batch, m, n, k, etc.)

        Returns:
            Dictionary with throughput metrics
        """
        import math

        mean_time = sum(times) / len(times) if times else 1.0

        metrics = {}

        # Extract dimensions from config (support both uppercase and lowercase)
        batch = config.get('batch', 1)
        m = config.get('m', config.get('M', 1))  # Output rows
        n = config.get('n', config.get('N', 1))  # Output cols / hidden size
        k = config.get('k', config.get('K', 1))  # Inner dimension

        # Samples per second (for batched operations)
        if 'batch' in config or 'seq_len' in config:
            samples = batch
            if 'seq_len' in config:
                samples *= config['seq_len']
            metrics['samples_per_sec'] = samples / mean_time

        # For matrix operations (check both lowercase and uppercase keys)
        dim_keys_lower = ['m', 'n', 'k']
        dim_keys_upper = ['M', 'N', 'K']
        has_lower = all(k in config for k in dim_keys_lower)
        has_upper = all(k in config for k in dim_keys_upper)

        if has_lower or has_upper:
            # FLOPs for GEMM: 2 * m * n * k
            total_flops = 2 * m * n * k * batch
            metrics['gflops'] = (total_flops / mean_time) / 1e9

            # Elements processed
            elements = m * n * batch
            metrics['elements_per_sec'] = elements / mean_time

            # Effective bandwidth (assuming 16 bytes per element for read+write)
            # Read: (m*k + k*n) * batch, Write: m*n * batch
            bytes_read = (m * k + k * n) * batch * 4  # Assume FP32
            bytes_write = m * n * batch * 4
            total_bytes = bytes_read + bytes_write
            metrics['bandwidth_gb_per_sec'] = (total_bytes / mean_time) / 1e9

        return metrics

    def benchmark(
        self,
        op_fn: Callable,
        op_name: str,
        inputs: Tuple[Any, ...],
        config: Optional[Dict[str, Any]] = None,
        reference_fn: Optional[Callable] = None
    ) -> Union[OperatorResult, ComparisonResult]:
        """Benchmark a single operator configuration.

        Args:
            op_fn: Custom operator function
            op_name: Name for the operator
            inputs: Input tuple (passed as op_fn(*inputs))
            config: Configuration dict describing input sizes
            reference_fn: Optional reference implementation for comparison

        Returns:
            OperatorResult if reference_fn is None, ComparisonResult otherwise
        """
        config = config or {}
        config['op_name'] = op_name

        if self.config.verbose:
            print(f"\nBenchmarking: {op_name}")
            print(f"  Config: {config}")

        # Run custom operator
        all_times = []
        all_hw_stats = []
        all_peak_memory = []

        for repeat in range(self.config.num_repeats):
            times, hw_stats, peak_mem = self._measure_operator(
                op_fn, inputs,
                num_iters=self.config.num_iters,
                warmup_iters=self.config.warmup_iters
            )
            all_times.extend(times)
            if hw_stats:
                all_hw_stats.append(hw_stats)
            all_peak_memory.append(peak_mem)

        # Compute statistics
        times_tensor = torch.tensor(all_times, dtype=torch.float32)
        mean_time = float(times_tensor.mean())
        std_time = float(times_tensor.std())
        min_time = float(times_tensor.min())
        max_time = float(times_tensor.max())
        median_time = float(times_tensor.median())

        # Aggregate hardware stats
        agg_hw_stats = None
        if all_hw_stats:
            # Simple aggregation: take the average of means
            agg_hw_stats = all_hw_stats[0]  # Could be smarter here

        # Compute throughput
        throughput = self._compute_throughput(all_times, config)

        # Check correctness if reference provided
        correctness_error = None
        if reference_fn is not None:
            with torch.no_grad():
                custom_out = op_fn(*inputs)
                ref_out = reference_fn(*inputs)
                correctness_error = float(torch.abs(custom_out - ref_out).max())

        result = OperatorResult(
            operator_name=op_name,
            config=config,
            mean_time=mean_time,
            std_time=std_time,
            min_time=min_time,
            max_time=max_time,
            median_time=median_time,
            raw_times=all_times,
            hardware_stats=agg_hw_stats,
            throughput=throughput,
            peak_memory_mb=max(all_peak_memory) if all_peak_memory else 0.0,
            correctness_error=correctness_error
        )

        # Print summary
        if self.config.verbose:
            print(f"  Mean time: {mean_time*1000:.3f} +/- {std_time*1000:.3f} ms")
            if throughput:
                print(f"  Throughput: ", end="")
                for name, value in throughput.items():
                    if name == 'gflops':
                        print(f"{value:.2f} GFLOPS", end=", ")
                    elif name == 'samples_per_sec':
                        print(f"{value:.2f} samples/s", end=", ")
                    elif name == 'bandwidth_gb_per_sec':
                        print(f"{value:.2f} GB/s", end=", ")
                print()
            if correctness_error is not None:
                print(f"  Max error vs reference: {correctness_error:.6e}")

        # Compare with reference if provided
        if reference_fn is not None:
            all_times_ref = []
            all_hw_stats_ref = []
            all_peak_memory_ref = []

            for repeat in range(self.config.num_repeats):
                times, hw_stats, peak_mem = self._measure_operator(
                    reference_fn, inputs,
                    num_iters=self.config.num_iters,
                    warmup_iters=self.config.warmup_iters
                )
                all_times_ref.extend(times)
                if hw_stats:
                    all_hw_stats_ref.append(hw_stats)
                all_peak_memory_ref.append(peak_mem)

            times_tensor_ref = torch.tensor(all_times_ref, dtype=torch.float32)
            mean_time_ref = float(times_tensor_ref.mean())
            std_time_ref = float(times_tensor_ref.std())

            ref_result = OperatorResult(
                operator_name=f"{op_name}_reference",
                config=config,
                mean_time=mean_time_ref,
                std_time=std_time_ref,
                min_time=float(times_tensor_ref.min()),
                max_time=float(times_tensor_ref.max()),
                median_time=float(times_tensor_ref.median()),
                raw_times=all_times_ref,
                hardware_stats=all_hw_stats_ref[0] if all_hw_stats_ref else None,
                throughput=self._compute_throughput(all_times_ref, config),
                peak_memory_mb=max(all_peak_memory_ref) if all_peak_memory_ref else 0.0
            )

            speedup = mean_time_ref / mean_time
            speedup_std = speedup * (std_time/mean_time + std_time_ref/mean_time_ref)

            comparison = ComparisonResult(
                custom_result=result,
                reference_result=ref_result,
                speedup=speedup,
                speedup_std=speedup_std,
                time_diff_ms=(mean_time_ref - mean_time) * 1000,
                improvement_pct=(1 - mean_time/mean_time_ref) * 100
            )

            if self.config.verbose:
                print(f"  Reference time: {mean_time_ref*1000:.3f} +/- {std_time_ref*1000:.3f} ms")
                print(f"  Speedup: {speedup:.2f}x (+/- {speedup_std:.2f})")
                print(f"  Improvement: {comparison.improvement_pct:.2f}%")

            self.results.append(comparison)
            return comparison

        self.results.append(result)
        return result

    def sweep(
        self,
        op_fn: Callable,
        op_name: str,
        input_generator: Callable[[Dict[str, Any]], Tuple[Any, ...]],
        param_grid: Dict[str, List[Any]],
        reference_fn: Optional[Callable] = None
    ) -> List[Union[OperatorResult, ComparisonResult]]:
        """Sweep over a parameter grid.

        Args:
            op_fn: Custom operator function
            op_name: Name for the operator
            input_generator: Function that takes config dict and returns input tuple
            param_grid: Dictionary mapping parameter names to lists of values
            reference_fn: Optional reference implementation

        Returns:
            List of results for each configuration
        """
        from itertools import product

        # Generate all configurations
        param_names = list(param_grid.keys())
        param_values = [param_grid[k] for k in param_names]
        configs = []

        for values in product(*param_values):
            config = dict(zip(param_names, values))
            configs.append(config)

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"Parameter Sweep: {op_name}")
            print(f"Total configurations: {len(configs)}")
            print(f"{'='*60}")

        sweep_results = []
        for i, config in enumerate(configs):
            if self.config.verbose:
                print(f"\n[{i+1}/{len(configs)}] Config: {config}")

            inputs = input_generator(config)
            result = self.benchmark(op_fn, op_name, inputs, config, reference_fn)
            sweep_results.append(result)

        return sweep_results

    def save_results(self, output_path: Optional[str] = None):
        """Save benchmark results to JSON.

        Args:
            output_path: Path to save results. If None, uses config setting.
        """
        if output_path is None:
            if self.config.output_dir is None:
                output_dir = Path("benchmark/operator_benchmark/results")
            else:
                output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = output_dir / f"benchmark_{timestamp}.json"

        output_path = Path(output_path)

        results_data = {
            'device_info': self.device_info,
            'config': asdict(self.config),
            'results': [r.to_dict() for r in self.results]
        }

        with open(output_path, 'w') as f:
            json.dump(results_data, f, indent=2, default=str)

        if self.config.verbose:
            print(f"\nResults saved to: {output_path}")

    def print_summary(self):
        """Print summary of all benchmark results."""
        print(f"\n{'='*80}")
        print("BENCHMARK SUMMARY")
        print(f"{'='*80}")
        print(f"Device: {self.device_info.get('name', 'Unknown')}")
        print(f"Total results: {len(self.results)}")

        for i, result in enumerate(self.results):
            print(f"\n[{i+1}] ", end="")

            if isinstance(result, ComparisonResult):
                custom = result.custom_result
                print(f"{custom.operator_name}: "
                      f"Speedup = {result.speedup:.2f}x "
                      f"({result.improvement_pct:+.1f}%)")
            else:
                print(f"{result.operator_name}: "
                      f"Time = {result.mean_time*1000:.3f} ms")


def create_nsys_command(
    script_path: str,
    output_name: str = "benchmark_report",
    nsys_args: str = "--trace=cuda,nvtx"
) -> str:
    """Create command to run script with Nsight Systems.

    Args:
        script_path: Path to Python script to profile
        output_name: Name for output file
        nsys_args: Additional nsys arguments

    Returns:
        Command string
    """
    return f"nsys profile {nsys_args} -o {output_name} python {script_path}"


def run_with_nsys(
    benchmark_fn: Callable,
    output_path: str = "benchmark_report",
    nsys_args: str = "--trace=cuda,nvtx -d 10"
):
    """Helper to run benchmark function with Nsight Systems profiling.

    Note: This is meant to be used via command line, not programmatically.

    Args:
        benchmark_fn: Benchmark function to run
        output_path: Output path for nsys report
        nsys_args: Nsys command arguments
    """
    print("To run with Nsight Systems, use the following command:")
    print(f"  nsys profile {nsys_args} -o {output_path} python your_script.py")
