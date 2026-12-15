"""Process-level resource monitoring for HTTP benchmarks."""

from dataclasses import asdict, dataclass
from math import isfinite
from statistics import mean
from threading import Event, Thread
from time import perf_counter

import psutil

MIB = 1024**2


@dataclass(frozen=True)
class ResourceSample:
    """One resource observation."""

    elapsed_seconds: float
    process_cpu_percent: float
    normalized_cpu_percent: float
    process_rss_mib: float
    process_threads: int
    system_cpu_percent: float
    available_memory_mib: float


class ResourceMonitor:
    """Sample CPU and memory usage of a target process."""

    def __init__(
        self,
        pid: int,
        interval: float = 0.1,
    ) -> None:

        if pid <= 0:
            raise ValueError("PID must be positive.")

        if not isfinite(interval) or interval <= 0:
            raise ValueError("Sampling interval must be finite and positive.")

        self.pid = pid
        self.interval = interval
        self.process = psutil.Process(pid)
        self.logical_cpus = psutil.cpu_count() or 1

        self.samples: list[ResourceSample] = []
        self.errors: list[str] = []

        self._stop_event = Event()
        self._thread: Thread | None = None

        self._started: float | None = None
        self._finished: float | None = None

        self._initial_cpu_time = 0.0
        self._final_cpu_time = 0.0

        self._initial_rss = 0.0
        self._final_rss = 0.0

    def _cpu_time(self) -> float:
        times = self.process.cpu_times()
        return times.user + times.system

    def _sample(self) -> None:

        assert self._started is not None

        cpu_percent = self.process.cpu_percent(interval=None)

        sample = ResourceSample(
            elapsed_seconds=(perf_counter() - self._started),
            process_cpu_percent=cpu_percent,
            normalized_cpu_percent=(cpu_percent / self.logical_cpus),
            process_rss_mib=(self.process.memory_info().rss / MIB),
            process_threads=self.process.num_threads(),
            system_cpu_percent=psutil.cpu_percent(interval=None),
            available_memory_mib=(psutil.virtual_memory().available / MIB),
        )

        self.samples.append(sample)

    def _run(self) -> None:

        try:
            # Prime CPU counters in the sampling thread.
            self.process.cpu_percent(interval=None)
            psutil.cpu_percent(interval=None)

            while not self._stop_event.wait(self.interval):
                self._sample()

        except psutil.Error as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")

    def start(self) -> None:

        if self._started is not None:
            raise RuntimeError("ResourceMonitor instances are single-use.")

        self._initial_rss = self.process.memory_info().rss / MIB

        self._initial_cpu_time = self._cpu_time()

        self._started = perf_counter()

        self._thread = Thread(
            target=self._run,
            name="resource-monitor",
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:

        if self._thread is None:
            raise RuntimeError("Resource monitor has not started.")

        if self._finished is not None:
            return

        self._stop_event.set()
        self._thread.join()

        self._finished = perf_counter()

        try:
            self._final_cpu_time = self._cpu_time()

            self._final_rss = self.process.memory_info().rss / MIB

        except psutil.Error as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")

    def summary(self) -> dict:

        if self._started is None or self._finished is None:
            raise RuntimeError("Stop the monitor before requesting a summary.")

        elapsed = self._finished - self._started

        if elapsed <= 0:
            raise RuntimeError("Invalid monitoring duration.")

        cpu_time = self._final_cpu_time - self._initial_cpu_time

        average_cpu = 100.0 * cpu_time / elapsed

        rss_values = [sample.process_rss_mib for sample in self.samples]

        normalized_cpu_values = [
            sample.normalized_cpu_percent for sample in self.samples
        ]

        system_cpu_values = [sample.system_cpu_percent for sample in self.samples]

        thread_values = [sample.process_threads for sample in self.samples]

        available_memory_values = [
            sample.available_memory_mib for sample in self.samples
        ]

        valid = not self.errors

        return {
            "pid": self.pid,
            "sampling_interval_seconds": self.interval,
            "duration_seconds": elapsed,
            "sample_count": len(self.samples),
            "logical_cpus": self.logical_cpus,
            "monitoring_success": valid,
            "errors": list(self.errors),
            "process_cpu_time_seconds": (cpu_time if valid else None),
            "mean_process_cpu_percent": (average_cpu if valid else None),
            "mean_normalized_cpu_percent": (
                average_cpu / self.logical_cpus if valid else None
            ),
            "max_sampled_normalized_cpu_percent": (
                max(normalized_cpu_values) if normalized_cpu_values else None
            ),
            "initial_rss_mib": self._initial_rss,
            "final_rss_mib": (self._final_rss if valid else None),
            "mean_sampled_rss_mib": (mean(rss_values) if rss_values else None),
            "max_sampled_rss_mib": max(
                [self._initial_rss] + rss_values + ([self._final_rss] if valid else [])
            ),
            "rss_growth_mib": (self._final_rss - self._initial_rss if valid else None),
            "mean_sampled_system_cpu_percent": (
                mean(system_cpu_values) if system_cpu_values else None
            ),
            "max_sampled_process_threads": (
                max(thread_values) if thread_values else None
            ),
            "min_sampled_available_memory_mib": (
                min(available_memory_values) if available_memory_values else None
            ),
            "samples": [asdict(sample) for sample in self.samples],
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.stop()
