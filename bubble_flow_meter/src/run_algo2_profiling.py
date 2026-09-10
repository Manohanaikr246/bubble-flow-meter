"""
run_algo2_profiling.py
Profiles Algorithm 2 (kymograph) using the same profiler.py harness built
for Algorithm 1 -- so both algorithms are measured identically.

Unlike Algorithm 1 (where "parallel" meant OpenCV's automatic internal
threading, toggled indirectly via cv2.setNumThreads), Algorithm 2's
parallelism is EXPLICIT and ours: Stage 1 (kymograph construction) is
deliberately split across worker processes via multiprocessing when
use_parallel=True. This makes the serial-vs-parallel comparison a direct,
clean test of code we wrote ourselves, not a library's internal behaviour.

No interactive ROI popup here -- profiling must run unattended, so the ROI
is hardcoded (same approach as Algorithm 1's run_profiling_*.py scripts).
Get your ROI values by running run_algo2.py once interactively first, and
copying the "ROI selected: x=... y=... w=... h=..." line it prints.

CRITICAL (Windows): all top-level code that leads to multiprocessing.Pool
MUST be inside `if __name__ == "__main__":`. On Windows, every worker
process re-imports this file from scratch; without this guard each worker
would re-run this entire script -- including creating its OWN pool of
workers -- causing runaway, unbounded process spawning. This is exactly
what caused the freeze/duplicate-output issue in earlier testing.
"""

import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, os.path.join(THIS_DIR, "algorithm2_kymograph"))


def main():
    from profiler import profile_run
    from algorithm2_kymograph import run_algorithm2, load_calibration

    # ---- CHANGE THESE PER VIDEO ----
    video_filename = "MVI_3235.mp4"
    video_path = "data/raw_videos/camera/MVI_3235.mp4"
    roi = (812, 3, 250, 1076)   # reused from your earlier MVI_3235 run
    expected_flow_ml_per_min = 10500
    run_label_base = "MVI3235"     # <-- short label used to tag results in summary.csv
    # ----------------------------------

    calibration = load_calibration(video_filename)

    print(f"\n{'='*60}")
    print(f"Algorithm 2 -- SERIAL (use_parallel=False) Stage 1")
    print(f"{'='*60}")
    serial_summary, serial_result = profile_run(
        func=run_algorithm2,
        func_args=(video_path, roi, calibration),
        func_kwargs={"use_parallel": False, "expected_flow_ml_per_min": expected_flow_ml_per_min},
        algo_name="algorithm2_kymograph",
        run_label=f"{run_label_base}_serial",
        use_cprofile=False,   # clean timing run -- see Algorithm 1's report for why this matters
    )

    print(f"\n{'='*60}")
    print(f"Algorithm 2 -- PARALLEL (use_parallel=True) Stage 1")
    print(f"{'='*60}")
    parallel_summary, parallel_result = profile_run(
        func=run_algorithm2,
        func_args=(video_path, roi, calibration),
        func_kwargs={"use_parallel": True, "expected_flow_ml_per_min": expected_flow_ml_per_min},
        algo_name="algorithm2_kymograph",
        run_label=f"{run_label_base}_parallel",
        use_cprofile=False,
    )

    speedup = serial_summary["total_time_sec"] / parallel_summary["total_time_sec"]
    print(f"\n{'='*60}")
    print(f"ALGORITHM 2 SPEEDUP SUMMARY")
    print(f"{'='*60}")
    print(f"Serial time   : {serial_summary['total_time_sec']:.3f} sec")
    print(f"Parallel time : {parallel_summary['total_time_sec']:.3f} sec")
    print(f"Speedup       : {speedup:.2f}x")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()