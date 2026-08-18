"""
run_profiling_MVI_3235_singlethread.py
Profiles Algorithm 1 on MVI_3235.mp4 with OpenCV FORCED to use only 1 thread.
"""

import sys
sys.path.insert(0, "src")

import cv2
cv2.setNumThreads(1)
print(f"OpenCV thread count forced to: {cv2.getNumThreads()}")

from profiler import profile_run
from bubble_detector import run_algorithm1

roi = (821, 0, 225, 1077)  # <-- UPDATE with your fresh ROI from bubble_detector.py

summary, result = profile_run(
    func=run_algorithm1,
    func_args=("data/raw_videos/camera/MVI_3235.mp4",),
    func_kwargs={"roi": roi, "var_threshold": 25, "max_lost_frames": 25},
    algo_name="algorithm1_blob_tracking",
    run_label="MVI_3235_singlethread",
    use_cprofile=False,
)

print(f"\nSingle-thread total_time_sec: {summary['total_time_sec']:.3f}")

































