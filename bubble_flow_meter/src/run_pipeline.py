"""
run_pipeline.py
Batch driver: reads manifest.csv (one row per video, with that video's own
calibration + detection parameters) and runs calibration + detection/tracking
for every video listed -- so nothing is hardcoded per video.

Usage:
    1. Fill in data/manifest.csv (copy manifest_template.csv and edit),
       one row per video, all 28 videos.
    2. Run: python src/run_pipeline.py
    3. Per-video calibration JSON, tracking CSV, and a combined summary
       CSV get saved automatically.

Adding a new video later = adding one row to manifest.csv. No code changes.
"""

import pandas as pd
from pathlib import Path

from calibration import calibrate_video, load_calibration
from bubble_detector import detect_and_track_video, save_detection_log


def run_for_video(row, calibrate_interactively=False):
    """
    Process a single video (one manifest row) end to end:
    calibration (if not already saved) + detection/tracking.
    """
    video_filename = row["video_filename"]
    video_path = f"data/raw_videos/{row['source']}/{video_filename}"

    print(f"\n{'='*60}")
    print(f"Processing: {video_filename}")
    print(f"{'='*60}")

    # --- Calibration: reuse if already saved, otherwise (optionally) run interactively ---
    try:
        calibration_data = load_calibration(video_filename)
        print("Loaded existing calibration.")
    except FileNotFoundError:
        if not calibrate_interactively:
            print(f"No saved calibration for {video_filename} -- skipping "
                  f"(run calibration.py for this video first, or pass "
                  f"calibrate_interactively=True to do it inline).")
            return None
        calibration_data = calibrate_video(
            reference_frame_path=row["reference_frame"],
            tick1_volume_ml=float(row["tick1_volume_ml"]),
            tick2_volume_ml=float(row["tick2_volume_ml"]),
            video_filename=video_filename,
            total_capacity_ml=float(row["capacity_ml"]),
        )

    # --- Detection + tracking, using THIS row's own parameters ---
    roi = (int(row["roi_x"]), int(row["roi_y"]), int(row["roi_w"]), int(row["roi_h"]))

    df = detect_and_track_video(
        video_path=video_path,
        roi=roi,
        min_blob_area=int(row["min_blob_area"]),
        max_blob_area=int(row["max_blob_area"]),
        var_threshold=int(row["var_threshold"]),
        history=300,
        max_gate_px=40,
        max_lost_frames=10,
        show_preview=False,
    )
    save_detection_log(df, video_filename)

    # --- Convert tracked positions to volume using this video's calibration ---
    slope = calibration_data["slope_ml_per_px"]
    intercept = calibration_data["intercept_ml"]
    df["volume_ml"] = slope * df["centroid_y"] + intercept

    return {
        "video_filename": video_filename,
        "capacity_ml": row["capacity_ml"],
        "source": row["source"],
        "num_tracks": df["track_id"].dropna().nunique(),
        "frames_matched": int(df["detected"].sum()),
        "total_frames": len(df),
    }


def run_all(manifest_path="data/manifest.csv", calibrate_interactively=False):
    manifest = pd.read_csv(manifest_path)
    summaries = []

    for _, row in manifest.iterrows():
        result = run_for_video(row, calibrate_interactively=calibrate_interactively)
        if result:
            summaries.append(result)

    summary_df = pd.DataFrame(summaries)
    out_path = Path("results") / "batch_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    print(f"\n\nBatch summary saved -> {out_path}")
    print(summary_df)
    return summary_df


if __name__ == "__main__":
    run_all("data/manifest.csv", calibrate_interactively=False)
