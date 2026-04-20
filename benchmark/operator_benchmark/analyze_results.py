#!/usr/bin/env python3
"""
Analyze and visualize benchmark results.

Usage:
    python -m benchmark.operator_benchmark.analyze_results results/benchmark_20260111_003946.json
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any


def load_results(filepath: str) -> Dict[str, Any]:
    """Load benchmark results from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def print_comparison_table(results: List[Dict[str, Any]]):
    """Print a comparison table for benchmark results."""
    print("\n" + "="*100)
    print(f"{'Operator':<30} {'Config':<25} {'Time (ms)':<12} {'Speedup':<10} {'Improvement':<12}")
    print("="*100)

    for r in results:
        if 'reference_result' in r:
            # Comparison result
            custom = r['custom_result']
            ref = r['reference_result']

            config_str = str(custom['config'])
            if 'batch' in custom['config']:
                config_str = f"batch={custom['config']['batch']}"
            if 'm' in custom['config']:
                config_str += f", m={custom['config']['m']}, n={custom['config']['n']}"

            time_ms = custom['mean_time'] * 1000
            speedup = r['speedup']
            improvement = r['improvement_pct']

            print(f"{custom['operator_name']:<30} {config_str:<25} {time_ms:<12.3f} {speedup:<10.2f}x {improvement:+<11.2f}%")
        else:
            # Single operator result
            config_str = str(r['config'])
            if 'batch' in r['config']:
                config_str = f"batch={r['config']['batch']}"
            if 'm' in r['config']:
                config_str += f", m={r['config']['m']}, n={r['config']['n']}"

            time_ms = r['mean_time'] * 1000

            print(f"{r['operator_name']:<30} {config_str:<25} {time_ms:<12.3f} {'-':<10} {'-':<12}")

    print("="*100)


def print_hardware_summary(results: List[Dict[str, Any]]):
    """Print summary of hardware metrics."""
    print("\n" + "="*100)
    print(f"{'Operator':<35} {'GPU %':<10} {'Memory (MB)':<15} {'Temp (°C)':<12} {'Power (W)':<12}")
    print("="*100)

    for r in results:
        # Get the correct result object
        if 'reference_result' in r:
            custom = r['custom_result']
        else:
            custom = r

        hw = custom.get('hardware_stats', {})
        name = custom['operator_name'][:34]

        gpu_util = hw.get('gpu_utilization', {}).get('mean', 0)
        gpu_max = hw.get('gpu_utilization', {}).get('max', 0)
        gpu_str = f"{gpu_util:.1f} ({gpu_max:.0f})"

        mem_used = hw.get('memory_used_mb', {}).get('mean', 0)
        mem_max = hw.get('memory_used_mb', {}).get('max', 0)
        mem_str = f"{mem_used:.0f} ({mem_max:.0f})"

        temp = hw.get('temperature', {}).get('mean', 0)
        temp_max = hw.get('temperature', {}).get('max', 0)
        temp_str = f"{temp:.0f} ({temp_max:.0f})" if temp > 0 else "-"

        power = hw.get('power_draw_mw', {}).get('mean', 0)
        power_max = hw.get('power_draw_mw', {}).get('max', 0)
        power_str = f"{power:.0f} ({power_max:.0f})" if power > 0 else "-"

        print(f"{name:<35} {gpu_str:<10} {mem_str:<15} {temp_str:<12} {power_str:<12}")

    print("="*100)


def print_throughput_table(results: List[Dict[str, Any]]):
    """Print throughput metrics."""
    print("\n" + "="*100)
    print(f"{'Operator':<30} {'Config':<25} {'GFLOPS':<12} {'Bandwidth (GB/s)':<18} {'Samples/s':<15}")
    print("="*100)

    for r in results:
        if 'reference_result' in r:
            custom = r['custom_result']
        else:
            custom = r

        config_str = str(custom['config'])
        if 'batch' in custom['config']:
            config_str = f"batch={custom['config']['batch']}"
        if 'm' in custom['config']:
            config_str += f", m={custom['config']['m']}"

        throughput = custom.get('throughput', {})
        gflops = throughput.get('gflops', 0)
        bw = throughput.get('bandwidth_gb_per_sec', 0)
        samples = throughput.get('samples_per_sec', 0)

        print(f"{custom['operator_name']:<30} {config_str:<25} {gflops:<12.2f} {bw:<18.2f} {samples:<15.2f}")

    print("="*100)


def compute_statistics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate statistics."""
    comparisons = [r for r in results if 'reference_result' in r]

    if not comparisons:
        return {}

    speedups = [r['speedup'] for r in comparisons]
    improvements = [r['improvement_pct'] for r in comparisons]

    return {
        'avg_speedup': sum(speedups) / len(speedups),
        'max_speedup': max(speedups),
        'min_speedup': min(speedups),
        'avg_improvement': sum(improvements) / len(improvements),
        'best_improvement': max(improvements),
        'worst_improvement': min(improvements)
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze benchmark results")
    parser.add_argument('filepath', help="Path to benchmark results JSON file")
    parser.add_argument('--sort', '-s', choices=['time', 'speedup', 'name'],
                       default='name', help="Sort results by field")
    parser.add_argument('--filter', '-f', help="Filter results by operator name (substring)")

    args = parser.parse_args()

    # Load results
    data = load_results(args.filepath)
    results = data['results']

    # Filter if specified
    if args.filter:
        results = [r for r in results if args.filter in r.get('custom_result', r).get('operator_name', '')]

    # Sort if specified
    if args.sort == 'time':
        results.sort(key=lambda r: r.get('custom_result', r).get('mean_time', 0))
    elif args.sort == 'speedup':
        comparisons = [r for r in results if 'reference_result' in r]
        others = [r for r in results if 'reference_result' not in r]
        comparisons.sort(key=lambda r: r['speedup'], reverse=True)
        results = comparisons + others

    # Print header
    print("\n" + "="*80)
    print("BENCHMARK RESULTS ANALYSIS")
    print("="*80)
    print(f"File: {args.filepath}")
    print(f"Device: {data['device_info'].get('name', 'Unknown')}")
    print(f"Total results: {len(results)}")

    # Print statistics
    stats = compute_statistics(results)
    if stats:
        print(f"\nSummary Statistics:")
        print(f"  Average speedup: {stats['avg_speedup']:.2f}x")
        print(f"  Max speedup: {stats['max_speedup']:.2f}x")
        print(f"  Min speedup: {stats['min_speedup']:.2f}x")
        print(f"  Average improvement: {stats['avg_improvement']:.2f}%")

    # Print tables
    print_comparison_table(results)
    print_throughput_table(results)
    print_hardware_summary(results)


if __name__ == "__main__":
    main()
