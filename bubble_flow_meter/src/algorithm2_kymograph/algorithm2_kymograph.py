"""
algorithm2_kymograph.py
Algorithm 2 -- Space-Time Image (Kymograph) bubble flow rate measurement.

PHILOSOPHY (distinct from Algorithm 1):
    Algorithm 1 detects a blob in each frame and tracks its centroid frame-by-frame.
    Algorithm 2 does NO per-frame blob detection or tracking at all. Instead it
    collapses each frame's tube-width into a single column of row-intensities,
    stacks those columns across the whole video into one 2D "space-time image"
    (the kymograph): X-axis = time (frame), Y-axis = position along the tube.
    A rising bubble becomes a DIAGONAL STREAK in this image, and its slope
    (position change / time) is read directly as velocity -> flow rate.

PARALLELIZATION STRUCTURE (the reason this algorithm is interesting):
    STAGE 1 -- build kymograph columns: each frame's row-averaging is completely
        INDEPENDENT of every other frame -> embarrassingly parallel. This is the
        stage we parallelize with multiprocessing (toggle: use_parallel).
    STAGE 2 -- detect diagonal streaks in the assembled image and compute slopes:
        operates on the whole assembled image at once -> inherently a single
        global operation, left serial.

    This gives a genuinely different parallel story from Algorithm 1 (whose
    parallelism was automatic/library-level and modest). Here we write EXPLICIT
    multiprocessing over a truly independent workload, so a real, larger speedup
    is expected on multi-core hardware for the parallelizable stage.

NOTE (Windows): all multiprocessing entry points are guarded under
    `if __name__ == "__main__":` -- required on Windows to avoid runaway
    process spawning.
"""

import cv2
import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
from multiprocessing import Pool, cpu_count

# Progress bars are a convenience, not a dependency -- if tqdm isn't installed
# the module still works, it just runs silently.
try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1: build the kymograph (parallelizable per-frame preprocessing)
# ─────────────────────────────────────────────────────────────────────────────

def _process_frame_batch(args):
    """
    Worker function for parallel kymograph construction.
    Reads a contiguous batch of frames from the video and returns their
    row-mean columns. Each worker opens its own VideoCapture (cv2 capture
    objects are not shareable across processes).

    args = (video_path, start_frame, end_frame, roi)
    Returns: (start_frame, list_of_column_arrays)
    """
    video_path, start_frame, end_frame, roi = args
    x, y, w, h = roi

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    columns = []
    for _ in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret:
            break
        roi_frame = frame[y:y + h, x:x + w]
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        columns.append(gray.mean(axis=1).astype(np.float32))
    cap.release()

    return start_frame, columns


def build_kymograph_serial(video_path, roi, show_progress=True):
    """
    STAGE 1, serial version: read every frame in order, collapse ROI width to
    a column of row-means, stack into the kymograph. Single-threaded control flow.

    show_progress: display a live tqdm progress bar. Overhead is negligible
    (microseconds per frame) and applies equally to the serial and parallel
    paths, so speedup ratios remain valid with it enabled. Set False for an
    absolutely pristine timing run.
    """
    x, y, w, h = roi
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    columns = []
    bar = None
    if show_progress and _HAS_TQDM:
        bar = tqdm(total=total_frames, desc="Stage 1 (serial)  ",
                   unit="frame", ncols=80, leave=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        roi_frame = frame[y:y + h, x:x + w]
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        columns.append(gray.mean(axis=1).astype(np.float32))
        if bar is not None:
            bar.update(1)

    if bar is not None:
        bar.close()
    cap.release()

    kymo = np.array(columns).T  # shape: (tube_height, num_frames)
    return kymo, fps


def build_kymograph_parallel(video_path, roi, num_workers=None, frames_per_batch=None,
                              show_progress=True):
    """
    STAGE 1, parallel version: split the video's frames into contiguous batches,
    process each batch in a separate process (each does independent row-averaging),
    then reassemble columns in the correct order.

    This is the explicitly-parallelized stage -- the whole point of Algorithm 2's
    parallel story. Frame row-averaging has zero cross-frame dependency, so it's
    embarrassingly parallel.

    show_progress: uses pool.imap (results stream back as each batch finishes)
    rather than pool.map (which blocks until everything is done), so a live
    progress bar is possible. imap preserves job order, so reassembly is still
    correct without extra sorting.
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if num_workers is None:
        num_workers = cpu_count()
    if frames_per_batch is None:
        frames_per_batch = max(1, total_frames // (num_workers * 4))

    # Build batch job list
    jobs = []
    start = 0
    while start < total_frames:
        end = min(start + frames_per_batch, total_frames)
        jobs.append((video_path, start, end, roi))
        start = end

    # Process batches in parallel
    results = []
    with Pool(processes=num_workers) as pool:
        iterator = pool.imap(_process_frame_batch, jobs)
        if show_progress and _HAS_TQDM:
            iterator = tqdm(iterator, total=len(jobs),
                            desc=f"Stage 1 ({num_workers} procs)",
                            unit="batch", ncols=80, leave=True)
        for r in iterator:
            results.append(r)

    # Reassemble in frame order
    results.sort(key=lambda r: r[0])
    all_columns = []
    for _, columns in results:
        all_columns.extend(columns)

    kymo = np.array(all_columns).T
    return kymo, fps


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2: detect diagonal streaks in the kymograph (serial, global operation)
# ─────────────────────────────────────────────────────────────────────────────

def detect_streaks(kymo, fps, calibration, min_streak_len_frames=30,
                   canny_low=50, canny_high=150, hough_threshold=40, max_line_gap=8,
                   min_abs_slope=None, max_abs_slope=None, expected_flow_ml_per_min=None):
    """
    STAGE 2: find diagonal streaks (bubble trajectories) in the assembled
    kymograph and convert each streak's slope to a flow rate.

    This operates on the whole assembled image at once -- inherently a single
    global operation, left serial (not parallelized).

    Uses background-subtracted kymograph (per-row median removed) so streaks pop,
    then Canny edges + probabilistic Hough transform to find diagonal segments.

    IMPORTANT (fixed after initial testing): a naive "reject only near-zero slope"
    filter (abs(px_per_frame) < 0.02) is far too permissive. The kymograph's
    dominant noise source is the tube's static tick marks flickering slightly
    frame-to-frame -- this produces thousands of near-HORIZONTAL Hough fragments
    (median |slope| ~0.03 px/frame in testing), which swamped the much rarer
    genuine bubble streaks (which cluster around |slope| ~3 px/frame for this
    footage). The fix is a slope BAND, not a lower bound: reject both near-zero
    (static noise) AND implausibly steep (short spurious fragments), keeping only
    slopes in the physically plausible range for a rising bubble.

    If min_abs_slope/max_abs_slope are not given, and expected_flow_ml_per_min is
    provided, a band is derived automatically around that expected value (0.5x to
    2x). This makes the filter self-calibrating per video rather than a fixed
    constant that only worked for one capacity.
    """
    slope_ml_per_px = calibration["slope_ml_per_px"]  # mL per pixel (vertical)

    if min_abs_slope is None or max_abs_slope is None:
        if expected_flow_ml_per_min is not None:
            expected_px_per_frame = (expected_flow_ml_per_min / 60) / fps / abs(slope_ml_per_px)
            min_abs_slope = expected_px_per_frame * 0.4
            max_abs_slope = expected_px_per_frame * 2.2
        else:
            # Conservative physically-motivated default band (derived from
            # 5000ml fast.mp4 testing): rejects static-noise fragments
            # (|slope| < ~1) and short spurious steep fragments (|slope| > ~6).
            min_abs_slope = 1.0
            max_abs_slope = 6.0

    # Emphasize moving features: subtract each row's median (static background)
    bg = np.median(kymo, axis=1, keepdims=True)
    diff = np.abs(kymo - bg)
    diff_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    edges = cv2.Canny(diff_norm, canny_low, canny_high)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=hough_threshold,
                            minLineLength=min_streak_len_frames, maxLineGap=max_line_gap)

    streaks = []
    if lines is not None:
        for l in lines:
            # cv2.HoughLinesP output shape varies slightly across OpenCV
            # versions/builds ((N,1,4) vs (N,4)) -- flatten defensively so
            # this works regardless of which shape this build returns.
            x1, y1, x2, y2 = np.asarray(l).reshape(-1)[:4]
            if x2 == x1:
                continue  # vertical line in kymo = no time progression, skip
            # slope in kymo = (position pixels) / (time frames)
            px_per_frame = (y2 - y1) / (x2 - x1)
            abs_slope = abs(px_per_frame)
            if abs_slope < min_abs_slope or abs_slope > max_abs_slope:
                continue  # outside the physically plausible band -> noise, skip

            px_per_sec = abs_slope * fps
            ml_per_sec = px_per_sec * abs(slope_ml_per_px)
            ml_per_min = ml_per_sec * 60

            streak_len_frames = abs(x2 - x1)
            streaks.append({
                "x1_frame": int(x1), "y1_px": int(y1),
                "x2_frame": int(x2), "y2_px": int(y2),
                "px_per_frame": px_per_frame,
                "flow_rate_ml_per_sec": ml_per_sec,
                "flow_rate_ml_per_min": ml_per_min,
                "streak_length_frames": int(streak_len_frames),
            })

    return pd.DataFrame(streaks), diff_norm


# ─────────────────────────────────────────────────────────────────────────────
# Full Algorithm 2 pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_algorithm2(video_path, roi, calibration, use_parallel=False,
                   num_workers=None, save_kymograph_to=None,
                   min_abs_slope=None, max_abs_slope=None, expected_flow_ml_per_min=None,
                   show_progress=True):
    """
    Full Algorithm 2 run: build kymograph (Stage 1, toggle serial/parallel) +
    detect streaks and compute flow rates (Stage 2, always serial).

    min_abs_slope/max_abs_slope/expected_flow_ml_per_min: see detect_streaks()
    docstring -- controls the physically-plausible slope band used to reject
    static-noise Hough fragments (tick-mark flicker) versus genuine bubble streaks.

    show_progress: show live progress bars / status lines during the run.

    Returns a DataFrame of detected streaks with per-streak flow rates.
    """
    mode = "PARALLEL" if use_parallel else "SERIAL"
    if show_progress:
        print(f"\n[Stage 1/2] Building kymograph ({mode})...")

    t0 = time.perf_counter()
    if use_parallel:
        kymo, fps = build_kymograph_parallel(video_path, roi, num_workers=num_workers,
                                             show_progress=show_progress)
    else:
        kymo, fps = build_kymograph_serial(video_path, roi, show_progress=show_progress)
    t1 = time.perf_counter()

    if show_progress:
        print(f"[Stage 1/2] Done in {t1 - t0:.2f}s -- kymograph shape {kymo.shape}")
        print(f"[Stage 2/2] Detecting streaks (edge detection + Hough transform)...")

    t2 = time.perf_counter()
    streaks_df, diff_img = detect_streaks(
        kymo, fps, calibration,
        min_abs_slope=min_abs_slope, max_abs_slope=max_abs_slope,
        expected_flow_ml_per_min=expected_flow_ml_per_min,
    )
    t3 = time.perf_counter()

    if show_progress:
        print(f"[Stage 2/2] Done in {t3 - t2:.2f}s")

    if save_kymograph_to is not None:
        Path(save_kymograph_to).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_kymograph_to), diff_img)
        if show_progress:
            print(f"Kymograph image saved -> {save_kymograph_to}")

    n = len(streaks_df)
    if n > 0:
        median_flow = streaks_df["flow_rate_ml_per_min"].median()
        print(f"Kymograph {kymo.shape}, {n} streaks detected, "
              f"median flow rate: {median_flow:.1f} mL/min")
    else:
        print(f"Kymograph {kymo.shape}, no streaks detected.")

    return streaks_df


def load_calibration(video_filename, save_dir="data/calibration"):
    path = Path(save_dir) / f"{Path(video_filename).stem}_calibration.json"
    if not path.exists():
        raise FileNotFoundError(f"No calibration found for {video_filename} at {path}")
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    print("This file (algorithm2_kymograph.py) is a LIBRARY module -- it is not")
    print("meant to be run directly, and has no video/ROI/calibration of its own.")
    print()
    print("To run Algorithm 2 on a video:")
    print("  -> use src/run_algo2.py            (interactive, one video at a time)")
    print("  -> use src/run_algo2_profiling.py  (profiling: serial vs parallel Stage 1)")
    print()
    print("Edit the 'CHANGE THESE' variables at the top of whichever of those")
    print("two scripts you need, then run THAT script instead of this one.")