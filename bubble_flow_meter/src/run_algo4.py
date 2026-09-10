"""
run_algo4.py
Interactive runner for Algorithm 4 (Robust PCA).
Edit the CHANGE lines below per video, then run.

Uses multiprocessing when use_parallel=True, so the entry point is guarded
with `if __name__ == "__main__":` -- required on Windows.
"""

import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, os.path.join(THIS_DIR, "algorithm4_rpca"))


def main():
    from algorithm4_rpca import (run_algorithm4, compute_flow_rate_from_positions,
                                 load_calibration)
    from bubble_detector import select_roi

    # ---- CHANGE THESE PER VIDEO ----
    video_filename = "5000 ml fast.mp4"
    video_path = "data/raw_videos/camera/5000 ml fast.mp4"
    reference_frame = "data/calibration/5000 ml fast_ref.jpg"
    # --------------------------------

    # ---- TUNING (usually leave as-is) ----
    batch_size = 300          # frames per RPCA problem; controls memory
    downsample_factor = 2     # 1 = full res (slower, ~2GB/batch), 2 = half (~0.5GB)
    max_iter = 30             # ALM iterations per batch
    use_parallel = False      # True = distribute batches across processes
    max_frames = None         # e.g. 1200 for a quick test; None = whole video
    # --------------------------------------

    calibration = load_calibration(video_filename)
    roi = select_roi(reference_frame)

    df = run_algorithm4(
        video_path, roi, calibration,
        use_parallel=use_parallel,
        batch_size=batch_size,
        downsample_factor=downsample_factor,
        max_iter=max_iter,
        max_frames=max_frames,
    )

    flow = compute_flow_rate_from_positions(df, min_run_frames=30)

    out_dir = os.path.join("results", "algorithm4", "logs")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(video_filename)[0]
    df.to_csv(os.path.join(out_dir, f"{stem}_positions.csv"), index=False)
    if len(flow):
        flow.to_csv(os.path.join(out_dir, f"{stem}_flow_rates.csv"), index=False)
        print()
        print(flow[["num_frames", "duration_sec",
                    "flow_rate_ml_per_min", "r_squared"]].round(2).to_string())
    else:
        print("\nNo usable runs found -- try a different ROI or a longer max_frames.")

    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
