import sys
sys.path.insert(0, "src")

import cv2
cv2.setNumThreads(1)
print(f"OpenCV thread count forced to: {cv2.getNumThreads()}")

from profiler import profile_run
from bubble_detector import run_algorithm1

roi = (352, 1, 111, 477)

summary, result = profile_run(
    func=run_algorithm1,
    func_args=("data/raw_videos/camera/5000 ml fast.mp4",),
    func_kwargs={"roi": roi, "var_threshold": 25, "max_lost_frames": 25},
    algo_name="algorithm1_blob_tracking",
    run_label="5000mlfast_singlethread",
    use_cprofile=False,
)
