"""
run_profiling_MVI_3235.py
Profiles Algorithm 1 on MVI_3235.mp4, using OpenCV default (multi-threaded) settings.
"""

import sys
sys.path.insert(0, "src")

from profiler import profile_run_full
from bubble_detector import run_algorithm1

roi = (821, 0, 225, 1077)  # <-- UPDATE with your fresh ROI from bubble_detector.py

clean, cprof, result = profile_run_full(
    func=run_algorithm1,
    func_args=("data/raw_videos/camera/MVI_3235.mp4",),
    func_kwargs={"roi": roi, "var_threshold": 25, "max_lost_frames": 25},
    algo_name="algorithm1_blob_tracking",
    run_label="MVI_3235",
)

print("\nDone. Clean-run numbers are the ones to trust for timing/CPU/memory/speedup math.")
print("cProfile-run function breakdown file is what to use for bottleneck analysis.")
