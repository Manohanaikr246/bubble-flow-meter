"""
run_algo4_profiling.py
Profiles Algorithm 4 (RPCA) with the same profiler.py harness used for
Algorithms 1 and 2, so all algorithms are measured identically.

PARALLELISATION UNDER TEST:
    Serial   -> batches processed one after another in this process.
    Parallel -> batches distributed across worker processes.
    The ALM iteration loop INSIDE each batch stays serial either way; it is
    inherently sequential (iteration N depends on N-1) and is deliberately not
    parallelised, per the project brief.

Each RPCA batch is far heavier than Algorithm 2's per-batch work (tens of SVDs
vs a single row-averaging pass), so there is much more useful work per unit of
fixed process-startup overhead -- this run tests whether that translates into a
better speedup than Algorithm 2 achieved.

No interactive ROI here -- profiling must run unattended. Paste the ROI printed
by a prior run_algo4.py run.

CRITICAL (Windows): entry point guarded with `if __name__ == "__main__":` or
worker processes re-import this file and spawn recursively.
"""

import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, os.path.join(THIS_DIR, "algorithm4_rpca"))


def main():
    from profiler import profile_run
    from algorithm4_rpca import run_algorithm4, load_calibration

    # ---- CHANGE THESE PER VIDEO ----
    video_filename = "5000 ml fast.mp4"
    video_path = "data/raw_videos/camera/5000 ml fast.mp4"
    roi = (362, 1, 97, 477)   # <-- the exact ROI you just drew in run_algo4.py      # paste from a prior run_algo4.py run
    run_label_base = "5000 ml fast"
    # --------------------------------

    # ---- TUNING (keep identical between the two runs, or the comparison is invalid) ----
    batch_size = 300
    downsample_factor = 2
    max_iter = 30
    max_frames = None             # None = whole video (much slower)
    # ------------------------------------------------------------------------------------

    calibration = load_calibration(video_filename)
    common = {
        "batch_size": batch_size,
        "downsample_factor": downsample_factor,
        "max_iter": max_iter,
        "max_frames": max_frames,
        "show_progress": True,
    }

    print(f"\n{'='*60}")
    print("Algorithm 4 -- SERIAL (batches processed sequentially)")
    print(f"{'='*60}")
    serial_summary, _ = profile_run(
        func=run_algorithm4,
        func_args=(video_path, roi, calibration),
        func_kwargs={**common, "use_parallel": False},
        algo_name="algorithm4_rpca",
        run_label=f"{run_label_base}_serial",
        use_cprofile=False,
    )

    print(f"\n{'='*60}")
    print("Algorithm 4 -- PARALLEL (batches across worker processes)")
    print(f"{'='*60}")
    parallel_summary, _ = profile_run(
        func=run_algorithm4,
        func_args=(video_path, roi, calibration),
        func_kwargs={**common, "use_parallel": True},
        algo_name="algorithm4_rpca",
        run_label=f"{run_label_base}_parallel",
        use_cprofile=False,
    )

    speedup = serial_summary["total_time_sec"] / parallel_summary["total_time_sec"]
    print(f"\n{'='*60}")
    print("ALGORITHM 4 SPEEDUP SUMMARY")
    print(f"{'='*60}")
    print(f"Serial time   : {serial_summary['total_time_sec']:.3f} sec")
    print(f"Parallel time : {parallel_summary['total_time_sec']:.3f} sec")
    print(f"Speedup       : {speedup:.2f}x")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()