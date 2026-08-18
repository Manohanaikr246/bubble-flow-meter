import sys
sys.path.insert(0, "src/algorithm2_kymograph")

from algorithm2_kymograph import run_algorithm2, load_calibration

roi = (352, 1, 111, 477)  # same ROI you already used for this video in Algorithm 1
calibration = load_calibration("5000 ml fast.mp4")  # reuses your existing calibration JSON

df = run_algorithm2(
    "data/raw_videos/camera/5000 ml fast.mp4",
    roi,
    calibration,
    use_parallel=False,
    expected_flow_ml_per_min=35000,
)

print(df[["streak_length_frames", "px_per_frame", "flow_rate_ml_per_min"]].describe())