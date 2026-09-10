"""
bubble_detector.py
Detects and TRACKS bubbles using adaptive background subtraction (MOG2)
plus a nearest-neighbor tracker that locks onto one bubble at a time and
ignores/rejects other simultaneously-visible blobs.

Since your videos each contain MULTIPLE bubble events over their length,
the tracker assigns a track_id to each continuous bubble trajectory. When
a tracked bubble is lost (reaches the end, or occlusion too long), the
tracker re-acquires the next clear blob as a NEW track.

This is the pre-Kalman baseline: linear-extrapolation prediction + nearest-
neighbor matching. Swapping in a real Kalman filter later only touches the
`predict_next_position()` and match-gating logic -- everything else
(output format, ROI, size filtering) stays the same.

Output (per video): a DataFrame/CSV with columns:
    frame_idx, timestamp_sec, track_id, centroid_x, centroid_y, blob_area, detected
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path


def select_roi(reference_frame_path):
    """Interactively select a rectangular ROI (x, y, w, h) around the tube."""
    image = cv2.imread(str(reference_frame_path))
    if image is None:
        raise IOError(f"Could not load reference frame: {reference_frame_path}")

    print("\n--- Draw a box around the TUBE only (drag with mouse, then press ENTER or SPACE) ---")
    roi = cv2.selectROI("Select tube ROI", image, showCrosshair=True)
    cv2.destroyWindow("Select tube ROI")

    x, y, w, h = roi
    if w == 0 or h == 0:
        raise ValueError("No ROI selected.")

    print(f"ROI selected: x={x}, y={y}, w={w}, h={h}")
    return (x, y, w, h)


class NearestNeighborTracker:
    """
    Simple single-target tracker with re-acquisition for sequential bubbles.

    Predicts next position via linear extrapolation (constant velocity),
    matches the nearest candidate blob within a gating distance, and
    ignores all other candidates that frame.

    If no candidate falls within the gate for `max_lost_frames` frames,
    the current track ends. The next frame with any valid candidate blob
    starts a NEW track (new track_id).
    """

    def __init__(self, max_gate_px=40, max_lost_frames=25):
        self.max_gate_px = max_gate_px
        self.max_lost_frames = max_lost_frames

        self.active = False
        self.track_id = 0
        self.last_y = None
        self.last_x = None
        self.velocity_y = 0.0
        self.lost_count = 0

    def predict_next_y(self):
        """Linear extrapolation. Swap this for a Kalman filter predict step later."""
        return self.last_y + self.velocity_y

    def start_new_track(self, x, y):
        self.track_id += 1
        self.active = True
        self.last_x = x
        self.last_y = y
        self.velocity_y = 0.0
        self.lost_count = 0
        return self.track_id

    def update(self, candidates):
        """
        candidates: list of (x, y, area) blob centroids this frame, already
                    size/shape filtered upstream.

        Returns: (track_id_or_None, matched_x_or_None, matched_y_or_None, detected_bool)
        """
        if not self.active:
            if len(candidates) == 0:
                return None, None, None, False
            # Start a new track on the first available candidate
            # (if multiple candidates and no prior track, pick the largest as the
            #  most likely genuine bubble to begin tracking)
            cx, cy, area = max(candidates, key=lambda c: c[2])
            tid = self.start_new_track(cx, cy)
            return tid, cx, cy, True

        # Active track: predict, then find nearest candidate within gate
        pred_y = self.predict_next_y()
        pred_x = self.last_x  # assume minimal horizontal drift frame-to-frame

        best = None
        best_dist = None
        for (cx, cy, area) in candidates:
            dist = ((cx - pred_x) ** 2 + (cy - pred_y) ** 2) ** 0.5
            if dist <= self.max_gate_px and (best_dist is None or dist < best_dist):
                best = (cx, cy, area)
                best_dist = dist

        if best is not None:
            cx, cy, area = best
            self.velocity_y = cy - self.last_y  # simple velocity update
            self.last_x, self.last_y = cx, cy
            self.lost_count = 0
            return self.track_id, cx, cy, True
        else:
            # No match this frame -- hold prediction, count as lost
            self.lost_count += 1
            self.last_y = pred_y  # coast on prediction
            if self.lost_count > self.max_lost_frames:
                self.active = False  # track ends; next candidate starts a new track
            return self.track_id, None, None, False


def detect_and_track_video(
    video_path,
    roi,
    min_blob_area=20,
    max_blob_area=5000,
    var_threshold=25,
    history=300,
    max_gate_px=40,
    max_lost_frames=10,
    show_preview=False,
):
    """
    Full detection + tracking pass over one video.

    Returns a DataFrame with per-frame track state (see module docstring).
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    x, y, w, h = roi

    backSub = cv2.createBackgroundSubtractorMOG2(
        history=history, varThreshold=var_threshold, detectShadows=False
    )
    tracker = NearestNeighborTracker(max_gate_px=max_gate_px, max_lost_frames=max_lost_frames)

    records = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        roi_frame = frame[y:y + h, x:x + w]
        gray_roi = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        gray_roi = cv2.GaussianBlur(gray_roi, (5, 5), 0)

        fg_mask = backSub.apply(gray_roi)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_blob_area <= area <= max_blob_area:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    # Add ROI offset back so centroid is in FULL-FRAME coordinates,
                    # matching calibration.py's tick positions (which are always
                    # full-frame, uncropped). Without this, a tight/offset ROI
                    # would silently misalign with the calibration formula.
                    cx = M["m10"] / M["m00"] + x
                    cy = M["m01"] / M["m00"] + y
                    candidates.append((cx, cy, area))

        track_id, mx, my, detected = tracker.update(candidates)

        records.append({
            "frame_idx": frame_idx,
            "timestamp_sec": frame_idx / fps,
            "track_id": track_id,
            "centroid_x": mx,
            "centroid_y": my,
            "num_candidates_this_frame": len(candidates),
            "detected": detected,
        })

        if show_preview:
            preview = roi_frame.copy()
            for (cx, cy, area) in candidates:
                # candidates are now in full-frame coords -- convert back to
                # ROI-local for drawing on the cropped preview image
                cv2.circle(preview, (int(cx - x), int(cy - y)), 3, (100, 100, 100), 1)
            if detected:
                cv2.circle(preview, (int(mx - x), int(my - y)), 5, (0, 0, 255), -1)
                cv2.putText(preview, f"id:{track_id}", (int(mx - x) + 8, int(my - y)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.imshow("Tracking preview (press 'q' to stop early)", preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1

    cap.release()
    if show_preview:
        cv2.destroyAllWindows()

    df = pd.DataFrame(records)
    n_tracks = df["track_id"].dropna().nunique()
    print(f"\nProcessed {frame_idx} frames from {video_path.name}")
    print(f"Detected {n_tracks} distinct bubble track(s) "
          f"({df['detected'].sum()} / {len(df)} frames matched, "
          f"{100 * df['detected'].mean():.1f}%)")

    return df


def save_detection_log(df, video_filename, save_dir="results/logs"):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{Path(video_filename).stem}_tracks.csv"
    df.to_csv(out_path, index=False)
    print(f"Tracking log saved -> {out_path}")
    return out_path


def run_algorithm1(video_path, roi, min_blob_area=20, max_blob_area=5000,
                    var_threshold=25, history=300, max_gate_px=40, max_lost_frames=25):
    """
    Non-interactive entry point for Algorithm 1 (background subtraction +
    nearest-neighbor tracking), for use with profiler.py.

    Unlike the __main__ block below, this takes ROI as a plain parameter --
    no cv2.selectROI() popup -- so it can run unattended inside an automated
    profiling loop. Returns the tracking DataFrame (profiler.py doesn't care
    about the return value's content, just that the function completes).
    """
    return detect_and_track_video(
        video_path=video_path,
        roi=roi,
        min_blob_area=min_blob_area,
        max_blob_area=max_blob_area,
        var_threshold=var_threshold,
        history=history,
        max_gate_px=max_gate_px,
        max_lost_frames=max_lost_frames,
        show_preview=False,  # never show a GUI window during profiling
    )


if __name__ == "__main__":
    # Example usage for a single video -- for batch runs across all 28 videos,
    # use run_pipeline.py instead, which reads per-video settings from manifest.csv
    reference_frame = "data/calibration/5000 ml fast_ref.jpg"
    video_path = "data/raw_videos/camera/5000 ml fast.mp4"
    video_filename = "5000 ml fast.mp4"

    roi = select_roi(reference_frame)

    df = detect_and_track_video(
        video_path=video_path,
        roi=roi,
        min_blob_area=20,
        max_blob_area=5000,
        var_threshold=25,
        history=300,
        max_gate_px=40,
        max_lost_frames=25,
        show_preview=True,
    )

    save_detection_log(df, video_filename)