#!/usr/bin/env python3
"""
Hardware monitoring for operator benchmarking.

Provides GPU utilization, memory, and compute metrics using pynvml.
"""

import time
import threading
from typing import Dict, Optional, Callable
from dataclasses import dataclass, field
from collections import deque


try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False
    print("Warning: pynvml not available. Install with: pip install nvidia-ml-py")


@dataclass
class HardwareSnapshot:
    """A snapshot of hardware state at a point in time."""
    timestamp: float
    gpu_utilization: float = 0.0  # Percentage
    memory_used_mb: float = 0.0
    memory_total_mb: float = 0.0
    memory_utilization: float = 0.0  # Percentage
    temperature: float = 0.0  # Celsius
    power_draw_mw: float = 0.0  # Milliwatts
    clock_sm_mhz: float = 0.0  # SM clock speed
    clock_memory_mhz: float = 0.0  # Memory clock speed
    pcie_throughput_mb: float = 0.0  # PCIe throughput


@dataclass
class HardwareStats:
    """Aggregated statistics over a measurement period."""
    gpu_utilization: Dict[str, float] = field(default_factory=dict)  # mean, max, min
    memory_used_mb: Dict[str, float] = field(default_factory=dict)
    memory_utilization: Dict[str, float] = field(default_factory=dict)
    temperature: Dict[str, float] = field(default_factory=dict)
    power_draw_mw: Dict[str, float] = field(default_factory=dict)
    pcie_throughput_mb: Dict[str, float] = field(default_factory=dict)


class HardwareMonitor:
    """Monitor GPU hardware metrics during kernel execution.

    Uses background thread sampling to avoid interfering with kernel timing.
    """

    def __init__(self, device_id: int = 0, sample_interval_ms: int = 10):
        """Initialize hardware monitor.

        Args:
            device_id: GPU device ID to monitor
            sample_interval_ms: Sampling interval in milliseconds
        """
        self.device_id = device_id
        self.sample_interval = sample_interval_ms / 1000.0  # Convert to seconds

        self._monitoring = False
        self._thread: Optional[threading.Thread] = None
        self._snapshots: deque = deque()

        # Previous values for computing throughput
        self._prev_pcie_rx_kb = 0
        self._prev_pcie_tx_kb = 0

        if PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
                self._available = True
            except Exception as e:
                print(f"Warning: Could not initialize NVML: {e}")
                self._available = False
        else:
            self._available = False

    @property
    def available(self) -> bool:
        """Check if hardware monitoring is available."""
        return self._available

    def _take_snapshot(self) -> HardwareSnapshot:
        """Take a single snapshot of current hardware state."""
        if not self._available:
            return HardwareSnapshot(timestamp=time.time())

        try:
            # GPU utilization
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            gpu_util = util.gpu

            # Memory info
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            mem_used_mb = mem_info.used / 1024**2
            mem_total_mb = mem_info.total / 1024**2
            mem_util = (mem_info.used / mem_info.total) * 100

            # Temperature
            try:
                temp = pynvml.nvmlDeviceGetTemperature(
                    self.handle, pynvml.NVML_TEMPERATURE_GPU
                )
            except pynvml.NVMLError:
                temp = 0.0

            # Power draw
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(self.handle)
            except pynvml.NVMLError:
                power = 0.0

            # Clock speeds
            try:
                sm_clock = pynvml.nvmlDeviceGetClockInfo(
                    self.handle, pynvml.NVML_CLOCK_SM
                )
                mem_clock = pynvml.nvmlDeviceGetClockInfo(
                    self.handle, pynvml.NVML_CLOCK_MEM
                )
            except pynvml.NVMLError:
                sm_clock = 0.0
                mem_clock = 0.0

            # PCIe throughput (need to compute from counters)
            pcie_throughput = 0.0
            try:
                # nvmlDeviceGetPcieThroughput returns an integer (KB/s)
                pci_throughput = pynvml.nvmlDeviceGetPcieThroughput(
                    self.handle, pynvml.NVML_PCIE_UTIL_COUNT
                )
                pcie_throughput = float(pci_throughput)  # KB/s
            except (pynvml.NVMLError, AttributeError):
                pass

            return HardwareSnapshot(
                timestamp=time.time(),
                gpu_utilization=float(gpu_util),
                memory_used_mb=mem_used_mb,
                memory_total_mb=mem_total_mb,
                memory_utilization=mem_util,
                temperature=float(temp),
                power_draw_mw=float(power),
                clock_sm_mhz=float(sm_clock),
                clock_memory_mhz=float(mem_clock),
                pcie_throughput_mb=pcie_throughput
            )
        except Exception as e:
            return HardwareSnapshot(timestamp=time.time())

    def _monitor_loop(self):
        """Background monitoring loop."""
        while self._monitoring:
            snapshot = self._take_snapshot()
            self._snapshots.append(snapshot)
            time.sleep(self.sample_interval)

    def start(self):
        """Start monitoring hardware."""
        if not self._available:
            return

        self._snapshots.clear()
        self._prev_pcie_rx_kb = 0
        self._prev_pcie_tx_kb = 0
        self._monitoring = True

        # Take one snapshot to initialize PCIe counters
        self._take_snapshot()

        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[HardwareSnapshot]:
        """Stop monitoring and return collected snapshots.

        Returns:
            List of hardware snapshots collected during monitoring
        """
        self._monitoring = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)

        return list(self._snapshots)

    def compute_stats(self, snapshots: list[HardwareSnapshot]) -> HardwareStats:
        """Compute aggregate statistics from snapshots.

        Args:
            snapshots: List of hardware snapshots

        Returns:
            Aggregated hardware statistics
        """
        if not snapshots:
            return HardwareStats()

        def _compute(values):
            if not values:
                return {"mean": 0.0, "max": 0.0, "min": 0.0, "std": 0.0}
            import torch
            t = torch.tensor(values, dtype=torch.float32)
            return {
                "mean": float(t.mean()),
                "max": float(t.max()),
                "min": float(t.min()),
                "std": float(t.std())
            }

        gpu_util = [s.gpu_utilization for s in snapshots]
        mem_used = [s.memory_used_mb for s in snapshots]
        mem_util = [s.memory_utilization for s in snapshots]
        temps = [s.temperature for s in snapshots if s.temperature > 0]
        power = [s.power_draw_mw / 1000.0 for s in snapshots if s.power_draw_mw > 0]  # W
        pcie = [s.pcie_throughput_mb for s in snapshots if s.pcie_throughput_mb > 0]

        return HardwareStats(
            gpu_utilization=_compute(gpu_util),
            memory_used_mb=_compute(mem_used),
            memory_utilization=_compute(mem_util),
            temperature=_compute(temps) if temps else {},
            power_draw_mw={"mean": float(sum(power)/len(power)) if power else 0.0,
                          "max": float(max(power)) if power else 0.0},
            pcie_throughput_mb=_compute(pcie) if pcie else {}
        )


def get_device_info(device_id: int = 0) -> Dict[str, str]:
    """Get GPU device information.

    Args:
        device_id: GPU device ID

    Returns:
        Dictionary with device information
    """
    info = {
        "name": "Unknown",
        "compute_capability": "0.0",
        "total_memory_mb": 0,
        "multiprocessor_count": 0,
        "max_clock_sm_mhz": 0,
        "max_clock_memory_mhz": 0,
        "pcie_gen": 0,
        "pcie_width": 0
    }

    if not PYNVML_AVAILABLE:
        return info

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)

        name = pynvml.nvmlDeviceGetName(handle)
        info["name"] = name if isinstance(name, str) else name.decode("utf-8")

        # Compute capability
        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        info["compute_capability"] = f"{major}.{minor}"

        # Memory
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        info["total_memory_mb"] = mem_info.total / 1024**2

        # Multiprocessor count (SM count)
        info["multiprocessor_count"] = pynvml.nvmlDeviceGetNumGpus(handle)

        try:
            info["multiprocessor_count"] = pynvml.nvmlDeviceGetAttribute(
                handle, pynvml.NVML_DEVICE_ATTRIBUTE_MULTIGPU_BOARD
            )
        except pynvml.NVMLError:
            pass

        # Max clocks
        try:
            info["max_clock_sm_mhz"] = pynvml.nvmlDeviceGetMaxClockInfo(
                handle, pynvml.NVML_CLOCK_SM
            )
            info["max_clock_memory_mhz"] = pynvml.nvmlDeviceGetMaxClockInfo(
                handle, pynvml.NVML_CLOCK_MEM
            )
        except pynvml.NVMLError:
            pass

        # PCIe info
        try:
            pci_info = pynvml.nvmlDeviceGetPcieInfo(handle)
            info["pcie_gen"] = pci_info.pcigen
            info["pcie_width"] = pci_info.pciewidth
        except pynvml.NVMLError:
            pass

    except Exception as e:
        print(f"Warning: Could not get device info: {e}")

    return info


def format_hardware_stats(stats: HardwareStats) -> str:
    """Format hardware statistics for printing.

    Args:
        stats: Hardware statistics to format

    Returns:
        Formatted string
    """
    lines = ["Hardware Metrics:"]

    if stats.gpu_utilization:
        u = stats.gpu_utilization
        lines.append(f"  GPU Utilization: {u.get('mean', 0):.1f}% "
                    f"(max: {u.get('max', 0):.1f}%, min: {u.get('min', 0):.1f}%)")

    if stats.memory_used_mb:
        m = stats.memory_used_mb
        lines.append(f"  Memory Used: {m.get('mean', 0):.1f} MB "
                    f"(max: {m.get('max', 0):.1f} MB)")

    if stats.temperature:
        t = stats.temperature
        lines.append(f"  Temperature: {t.get('mean', 0):.1f} C "
                    f"(max: {t.get('max', 0):.1f} C)")

    if stats.power_draw_mw:
        p = stats.power_draw_mw
        lines.append(f"  Power Draw: {p.get('mean', 0):.1f} W "
                    f"(max: {p.get('max', 0):.1f} W)")

    if stats.pcie_throughput_mb and stats.pcie_throughput_mb.get('mean', 0) > 0:
        p = stats.pcie_throughput_mb
        lines.append(f"  PCIe Throughput: {p.get('mean', 0):.1f} MB/s "
                    f"(max: {p.get('max', 0):.1f} MB/s)")

    return "\n".join(lines)
