"""Nonblocking, optional process-level resource snapshots around an API operation."""

from dataclasses import dataclass
from time import perf_counter

from visual_asset_intelligence.mlops.telemetry import ResourceObservation

MIB = 1024**2


@dataclass(frozen=True)
class ProcessSnapshot:
    timestamp: float
    cpu_seconds: float
    rss_mib: float


def _snapshot(process) -> ProcessSnapshot:
    cpu = process.cpu_times()
    # Do not include children or I/O wait in process CPU time.
    stamp = perf_counter()
    rss = process.memory_info().rss / MIB
    return ProcessSnapshot(stamp, cpu.user + cpu.system, rss)


@dataclass
class ResourceProbe:
    """No worker thread, no CPU-percent warm-up, no blocking sample interval."""

    process: object
    initial: ProcessSnapshot
    memory_reader: object

    @classmethod
    def start(cls) -> "ResourceProbe | None":
        try:
            # psutil is an existing optional vision dependency.
            import psutil

            process = psutil.Process()
            return cls(process, _snapshot(process), psutil.virtual_memory)
        except Exception:
            # Missing optional dependency or restricted OS counters.
            return None

    def finish(self) -> ResourceObservation | None:
        try:
            final = _snapshot(self.process)
            memory = self.memory_reader()
            return ResourceObservation(
                sample_interval_ms=(final.timestamp - self.initial.timestamp) * 1000,
                process_cpu_time_ms=(final.cpu_seconds - self.initial.cpu_seconds)
                * 1000,
                rss_before_mib=self.initial.rss_mib,
                rss_after_mib=final.rss_mib,
                host_available_ram_mib=memory.available / MIB,
                host_total_ram_mib=memory.total / MIB,
                host_ram_used_percent=memory.percent,
            )
        except Exception:
            # Invalid/regressed counters or failed sampling must not drop inference.
            return None
