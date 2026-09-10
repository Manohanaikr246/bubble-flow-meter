"""
flow_calculator.py
Takes the tracking output (from bubble_detector.py) and calibration
(from calibration.py), and computes flow rate for each tracked bubble.

For each track_id (one bubble's continuous journey through the tube):
    1. Convert its pixel positions -> volume readings (using calibration)
    2. Fit a line: volume vs time (linear regression across all its frames)
    3. The SLOPE of that line = flow rate (mL/sec), converted to mL/min

Using a linear fit across all frames of a track (not just first/last frame)
is more robust to single-frame jitter than a simple two-point calculation.

Tracks shorter than `min_track_frames` are discarded as likely noise,
not genuine bubble passages.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path


def load_calibration(video_filename, save_dir="data/calibration"):
    path = Path(save_dir) / f"{Path(video_filename).stem}_calibration.json"
    if not path.exists():
        raise FileNotFoundError(f"No calibration found for {video_filename} at {path}")
    with open(path, "r") as f:
        return json.load(f)


def load_tracks(video_filename, save_dir="results/logs"):
    path = Path(save_dir) / f"{Path(video_filename).stem}_tracks.csv"
    if not path.exists():
        raise FileNotFoundError(f"No tracking log found for {video_filename} at {path}")
    return pd.read_csv(path)


def compute_flow_rates(df_tracks, calibration_data, min_track_frames=50):
    """
    Compute flow rate for each valid track in a tracking DataFrame.

    Args:
        df_tracks: DataFrame from bubble_detector.py (frame_idx, timestamp_sec,
                    track_id, centroid_y, detected, ...)
        calibration_data: dict from calibration.py (slope_ml_per_px, intercept_ml)
        min_track_frames: minimum matched frames for a track to be trusted as
                           a real bubble (shorter tracks are treated as noise)

    Returns:
        DataFrame, one row per valid track, with columns:
            track_id, num_frames, start_time_sec, end_time_sec, duration_sec,
            start_volume_ml, end_volume_ml, volume_change_ml,
            flow_rate_ml_per_sec, flow_rate_ml_per_min, r_squared
    """
    slope = calibration_data["slope_ml_per_px"]
    intercept = calibration_data["intercept_ml"]

    detected = df_tracks[df_tracks["detected"] == True].copy()
    detected["volume_ml"] = slope * detected["centroid_y"] + intercept

    results = []

    for track_id, group in detected.groupby("track_id"):
        n = len(group)
        if n < min_track_frames:
            continue  # likely noise, not a real bubble passage

        t = group["timestamp_sec"].values
        v = group["volume_ml"].values

        # Linear regression: volume = m * time + c  -> m is the flow rate (mL/sec)
        A = np.vstack([t, np.ones_like(t)]).T
        m, c = np.linalg.lstsq(A, v, rcond=None)[0]

        # R^2 goodness of fit -- how "clean"/linear this track's motion was
        v_pred = m * t + c
        ss_res = np.sum((v - v_pred) ** 2)
        ss_tot = np.sum((v - np.mean(v)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        flow_rate_ml_per_sec = abs(m)
        flow_rate_ml_per_min = flow_rate_ml_per_sec * 60

        results.append({
            "track_id": track_id,
            "num_frames": n,
            "start_time_sec": t.min(),
            "end_time_sec": t.max(),
            "duration_sec": t.max() - t.min(),
            "start_volume_ml": v[0],
            "end_volume_ml": v[-1],
            "volume_change_ml": v[-1] - v[0],
            "flow_rate_ml_per_sec": flow_rate_ml_per_sec,
            "flow_rate_ml_per_min": flow_rate_ml_per_min,
            "r_squared": r_squared,
        })

    return pd.DataFrame(results).sort_values("start_time_sec").reset_index(drop=True)


def summarize_video_flow_rate(flow_df, r_squared_threshold=0.9):
    """
    Combine per-track flow rates into a single representative flow rate
    for the video, using only "clean" tracks (high linearity fit).
    """
    clean = flow_df[flow_df["r_squared"] >= r_squared_threshold]
    if len(clean) == 0:
        print("Warning: no tracks met the R^2 quality threshold -- using all tracks instead.")
        clean = flow_df

    return {
        "num_tracks_used": len(clean),
        "num_tracks_total": len(flow_df),
        "mean_flow_rate_ml_per_min": clean["flow_rate_ml_per_min"].mean(),
        "median_flow_rate_ml_per_min": clean["flow_rate_ml_per_min"].median(),
        "std_flow_rate_ml_per_min": clean["flow_rate_ml_per_min"].std(),
    }


def process_video(video_filename, min_track_frames=50, r_squared_threshold=0.9):
    """Full pipeline: load calibration + tracks, compute flow rates, summarize."""
    calibration_data = load_calibration(video_filename)
    df_tracks = load_tracks(video_filename)

    flow_df = compute_flow_rates(df_tracks, calibration_data, min_track_frames=min_track_frames)

    save_dir = Path("results/logs")
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{Path(video_filename).stem}_flow_rates.csv"
    flow_df.to_csv(out_path, index=False)
    print(f"Per-track flow rates saved -> {out_path}")

    summary = summarize_video_flow_rate(flow_df, r_squared_threshold=r_squared_threshold)

    print(f"\n{'='*50}")
    print(f"Flow rate summary for {video_filename}")
    print(f"{'='*50}")
    print(f"Valid bubble tracks found : {len(flow_df)}")
    print(f"Tracks used in summary    : {summary['num_tracks_used']} (R^2 >= {r_squared_threshold})")
    print(f"Mean flow rate            : {summary['mean_flow_rate_ml_per_min']:.2f} mL/min")
    print(f"Median flow rate          : {summary['median_flow_rate_ml_per_min']:.2f} mL/min")
    print(f"Std dev                   : {summary['std_flow_rate_ml_per_min']:.2f} mL/min")

    return flow_df, summary


if __name__ == "__main__":
    video_filename = "5000 ml fast.mp4"
    flow_df, summary = process_video(video_filename, min_track_frames=50, r_squared_threshold=0.9)
    print("\nPer-track detail:")
    print(flow_df.to_string())