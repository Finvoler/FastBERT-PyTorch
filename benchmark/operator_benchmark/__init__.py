"""
Operator Benchmark Framework

A flexible framework for benchmarking custom operators against reference implementations.
"""

from .benchmark import (
    OperatorBenchmark,
    BenchmarkConfig,
    OperatorResult,
    ComparisonResult,
    create_nsys_command,
    run_with_nsys
)

from .hardware_monitor import (
    HardwareMonitor,
    HardwareSnapshot,
    HardwareStats,
    get_device_info,
    format_hardware_stats
)

__all__ = [
    # Core benchmark
    'OperatorBenchmark',
    'BenchmarkConfig',
    'OperatorResult',
    'ComparisonResult',

    # Hardware monitoring
    'HardwareMonitor',
    'HardwareSnapshot',
    'HardwareStats',
    'get_device_info',
    'format_hardware_stats',

    # Utilities
    'create_nsys_command',
    'run_with_nsys'
]
