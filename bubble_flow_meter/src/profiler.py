"""
profiler.py
A generic, algorithm-agnostic, video-agnostic profiling harness.
"""

import time
import threading
import cProfile
import pstats
import io
import os
import platform
from pathlib import Path
from datetime import datetime

import psutil
import pandas as pd


class ResourceMonitor:
    def __init__(self, interval_sec=0.2):
        self.interval_sec = interval_sec
        self.process = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread = None
        self.samples = []

    def _run(self):
        self.process.cpu_percent(interval=None)
        start = time.perf_counter()
        while not self._stop_event.is_set():
            t = time.perf_counter() - start
            cpu = self.process.cpu_percent(interval=None)
            mem_mb = self.process.memory_info().rss / (1024 * 1024)
            n_threads = self.process.num_threads()
            self.samples.append({
                "t_sec": t,
                "cpu_percent": cpu,
                "memory_mb": mem_mb,
                "num_threads": n_threads,
            })
            time.sleep(self.interval_sec)

    def start(self):
        self.samples = []
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval_sec + 1)


def profile_run(
    func,
    func_args=(),
    func_kwargs=None,
    algo_name="unnamed_algorithm",
    run_label="default",
    sample_interval_sec=0.2,
    use_cprofile=True,
    output_dir="results/profiling",
    top_n_cprofile_functions=15,
):
    func_kwargs = func_kwargs or {}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    monitor = ResourceMonitor(interval_sec=sample_interval_sec)
    profiler = cProfile.Profile() if use_cprofile else None

    print(f"\n{'='*60}")
    print(f"Profiling: {algo_name} [{run_label}]")
    print(f"{'='*60}")

    monitor.start()
    wall_start = time.perf_counter()

    if profiler:
        profiler.enable()

    result = func(*func_args, **func_kwargs)

    if profiler:
        profiler.disable()

    wall_end = time.perf_counter()
    monitor.stop()

    total_time_sec = wall_end - wall_start
    samples = monitor.samples

    if samples:
        cpu_values = [s["cpu_percent"] for s in samples]
        mem_values = [s["memory_mb"] for s in samples]
        thread_values = [s["num_threads"] for s in samples]
        avg_cpu = sum(cpu_values) / len(cpu_values)
        peak_cpu = max(cpu_values)
        avg_mem_mb = sum(mem_values) / len(mem_values)
        peak_mem_mb = max(mem_values)
        peak_threads = max(thread_values)
    else:
        avg_cpu = peak_cpu = avg_mem_mb = peak_mem_mb = peak_threads = None

    ts_path = output_dir / f"{algo_name}_{run_label}_{timestamp}_timeseries.csv"
    pd.DataFrame(samples).to_csv(ts_path, index=False)

    cprofile_path = None
    if profiler:
        cprofile_path = output_dir / f"{algo_name}_{run_label}_{timestamp}_cprofile.txt"
        s = io.StringIO()
        ps = pstats.Stats(profiler, stream=s).sort_stats("cumulative")
        ps.print_stats(top_n_cprofile_functions)
        with open(cprofile_path, "w") as f:
            f.write(s.getvalue())

    summary = {
        "algo_name": algo_name,
        "run_label": run_label,
        "timestamp": timestamp,
        "total_time_sec": total_time_sec,
        "avg_cpu_percent": avg_cpu,
        "peak_cpu_percent": peak_cpu,
        "avg_memory_mb": avg_mem_mb,
        "peak_memory_mb": peak_mem_mb,
        "peak_thread_count": peak_threads,
        "num_logical_cores": psutil.cpu_count(logical=True),
        "num_physical_cores": psutil.cpu_count(logical=False),
        "platform": platform.platform(),
        "timeseries_file": str(ts_path),
        "cprofile_file": str(cprofile_path) if cprofile_path else None,
    }

    summary_path = output_dir / "summary.csv"
    summary_df_row = pd.DataFrame([summary])
    if summary_path.exists():
        summary_df_row.to_csv(summary_path, mode="a", header=False, index=False)
    else:
        summary_df_row.to_csv(summary_path, mode="w", header=True, index=False)

    print(f"Total time        : {total_time_sec:.3f} sec")
    print(f"Avg / Peak CPU%   : {avg_cpu:.1f}% / {peak_cpu:.1f}%" if avg_cpu is not None else "CPU%: n/a")
    print(f"Avg / Peak memory : {avg_mem_mb:.1f} MB / {peak_mem_mb:.1f} MB" if avg_mem_mb is not None else "Memory: n/a")
    print(f"Peak thread count : {peak_threads}")
    print(f"Logical cores available on this machine: {summary['num_logical_cores']}")
    print(f"Time-series saved -> {ts_path}")
    if cprofile_path:
        print(f"Function breakdown saved -> {cprofile_path}")
    print(f"Summary row appended -> {summary_path}")

    return summary, result


def profile_run_full(func, func_args=(), func_kwargs=None, algo_name="unnamed_algorithm",
                      run_label="default", sample_interval_sec=0.2, output_dir="results/profiling",
                      top_n_cprofile_functions=15):
    print(f"\n### Clean run (no cProfile) -- use this run's numbers for timing/CPU/memory/speedup ###")
    clean_summary, result = profile_run(
        func=func, func_args=func_args, func_kwargs=func_kwargs,
        algo_name=algo_name, run_label=f"{run_label}_clean",
        sample_interval_sec=sample_interval_sec, use_cprofile=False,
        output_dir=output_dir,
    )

    print(f"\n### cProfile run (function breakdown ONLY -- its own timing number is inflated, ignore it) ###")
    cprofile_summary, _ = profile_run(
        func=func, func_args=func_args, func_kwargs=func_kwargs,
        algo_name=algo_name, run_label=f"{run_label}_cprofile",
        sample_interval_sec=sample_interval_sec, use_cprofile=True,
        output_dir=output_dir, top_n_cprofile_functions=top_n_cprofile_functions,
    )

    overhead_pct = 100 * (cprofile_summary["total_time_sec"] - clean_summary["total_time_sec"]) / clean_summary["total_time_sec"]
    print(f"\n{'='*60}")
    print(f"cProfile overhead check: cProfile run took {overhead_pct:.1f}% longer than the clean run.")
    print(f"-> Use CLEAN run's total_time_sec ({clean_summary['total_time_sec']:.3f} sec) for any speedup/efficiency math.")
    print(f"-> Use CPROFILE run's function breakdown file for bottleneck analysis only.")
    print(f"{'='*60}")

    return clean_summary, cprofile_summary, result


def compute_speedup(serial_summary, parallel_summary, num_cores_used=None):
    serial_time = serial_summary["total_time_sec"]
    parallel_time = parallel_summary["total_time_sec"]
    speedup = serial_time / parallel_time

    if num_cores_used is None:
        num_cores_used = parallel_summary["avg_cpu_percent"] / 100.0

    parallel_efficiency = speedup / num_cores_used if num_cores_used > 0 else None

    result = {
        "serial_time_sec": serial_time,
        "parallel_time_sec": parallel_time,
        "speedup": speedup,
        "estimated_cores_used": num_cores_used,
        "parallel_efficiency": parallel_efficiency,
    }

    print(f"\n{'='*60}")
    print(f"SPEEDUP / EFFICIENCY ANALYSIS")
    print(f"{'='*60}")
    print(f"Serial (1 thread) time   : {serial_time:.3f} sec")
    print(f"Parallel (default) time  : {parallel_time:.3f} sec")
    print(f"Speedup                  : {speedup:.2f}x")
    print(f"Estimated cores used     : {num_cores_used:.1f}")
    print(f"Parallel efficiency      : {parallel_efficiency:.1%}" if parallel_efficiency else "n/a")
    print(f"{'='*60}")

    return result


if __name__ == "__main__":
    def dummy_workload(n=5_000_000):
        total = 0
        for i in range(n):
            total += i * i
        return total

    summary, result = profile_run(
        func=dummy_workload,
        func_args=(),
        func_kwargs={"n": 5_000_000},
        algo_name="selftest_dummy",
        run_label="baseline",
    )
    print("\nSelf-test result:", result)
