"""
run_algo2.py
Runner for Algorithm 2 (kymograph / space-time image).
Edit the four CHANGE lines below per video, then run.
"""

import os
import sys

# Robust, absolute path to src/ and src/algorithm2_kymograph -- works no matter
# where this script is launched FROM (terminal, IDE "Run" button, etc.)
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, os.path.join(THIS_DIR, "algorithm2_kymograph"))

from algorithm2_kymograph import run_algorithm2, load_calibration
from bubble_detector import select_roi  # shared interactive ROI tool -- same one Algorithm 1 uses

# ---- CHANGE THESE FOUR LINES PER VIDEO ----
video_filename = "500 slow (2).mp4"
video_path = "data/raw_videos/camera/500 slow (2).mp4"
reference_frame = "data/calibration/500ml_ref.jpg"
expected_flow_ml_per_min = 1123   # rough ballpark; see note below
# ------------------------------------------------
# How to set expected_flow_ml_per_min: doesn't need to be precise -- it only
# controls which slope BAND is searched (0.4x to 2.2x of this value), so being
# off by 2x is fine, but using the WRONG video's number silently excludes every
# real streak (this happened once already). Cheapest way to get a rough value:
# check Algorithm 1's flow_calculator.py summary for this same video
# (results/logs/<video>_flow_rates.csv) and use its mean/median as your estimate.
 
calibration = load_calibration(video_filename)

# Interactive: draw a box around the tube, same as Algorithm 1 -- does NOT require
# Algorithm 1 to have been run first, just reuses the same shared selection tool.
roi = select_roi(reference_frame)

df = run_algorithm2(
    video_path, roi, calibration,
    use_parallel=False,
    expected_flow_ml_per_min=expected_flow_ml_per_min,
)

if len(df) == 0:
    print("\nNo streaks detected at all -- this video/ROI/expected_flow combination")
    print("found nothing usable. Try a different ROI, or widen the slope band by")
    print("adjusting expected_flow_ml_per_min, before concluding the video itself fails.")
elif len(df) < 10:
    print(f"\nWarning: only {len(df)} streak(s) detected -- too few for a reliable")
    print("median/statistics. Treat this result as unreliable, not a real measurement.")
    print(df[["streak_length_frames", "px_per_frame", "flow_rate_ml_per_min"]])
else:
    print(df[["streak_length_frames", "px_per_frame", "flow_rate_ml_per_min"]].describe())