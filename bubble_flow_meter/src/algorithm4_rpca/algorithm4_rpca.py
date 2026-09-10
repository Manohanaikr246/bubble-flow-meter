"""
algorithm4_rpca.py
Algorithm 4 -- Robust Principal Component Analysis (RPCA) bubble flow rate measurement.

PHILOSOPHY (distinct from Algorithms 1 and 2):
    Algorithm 1 (MOG2): per-pixel STREAMING STATISTICS, updated frame by frame.
    Algorithm 2 (kymograph): GEOMETRIC line-finding in an aggregated space-time image.
    Algorithm 4 (RPCA): GLOBAL CONVEX OPTIMIZATION. It treats a block of frames as
        one big matrix D and solves for a decomposition

            D = L + S

        where L is LOW-RANK (the static background: tube walls, tick marks, glare --
        things that barely change, so they live in a very low-dimensional subspace)
        and S is SPARSE (the few pixels that genuinely change: the bubble).

    No motion model, no per-frame segmentation, no line detection. The bubble is
    recovered as "whatever cannot be explained by a low-rank background".

SOLVER: Principal Component Pursuit via Inexact Augmented Lagrange Multiplier (IALM).
    Each iteration alternates:
        L <- singular value thresholding of (D - S + Y/mu)     [via truncated SVD]
        S <- soft thresholding of (D - L + Y/mu)
        Y <- Y + mu*(D - L - S);  mu <- rho*mu
    until ||D - L - S||_F / ||D||_F < tol.

PARALLELIZATION STRUCTURE (two layers, opposite answers -- this is the interesting part):
    INHERENTLY SERIAL -- the ALM iteration loop. Iteration N consumes iteration N-1's
        L, S and Y. This is a true sequential dependency and is deliberately NOT
        parallelized, per the project brief's instruction that inherently serial
        computations should remain serial.
    PARALLELIZABLE -- across BATCHES. The video is split into independent blocks of
        frames; each block is its own self-contained matrix problem with zero
        dependency on any other block. These are distributed across worker processes
        (toggle: use_parallel).

    Note the contrast with Algorithm 2: there, each parallel unit was a cheap
    row-averaging pass, so fixed process-startup overhead dominated on short videos.
    Here each parallel unit is a full RPCA solve (tens of SVDs), so there is far more
    real work per unit of overhead.

MEMORY (why batching is mandatory, not an optimisation):
    A full-resolution, full-length matrix for a 250x1076 ROI over 15,675 frames is
    ~4.2e9 entries. RPCA needs D, L, S and Y simultaneously -> ~63 GB in float32,
    which does not fit in 32 GB of RAM. Batching at ~500 frames brings this to ~2 GB
    (full res) or ~0.5 GB (2x downsampled), which is comfortable on ordinary hardware.

CPU ONLY: no GPU is used, deliberately, so that profiling results are directly
    comparable against the other algorithms in this project (all CPU-bound).

NOTE (Windows): any script that calls the parallel path MUST guard its entry point
    with `if __name__ == "__main__":`, or worker processes will re-import and
    re-spawn recursively.
"""

import cv2
import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
from multiprocessing import Pool, cpu_count

from scipy.sparse.linalg import svds

# Shared, detector-agnostic association component. Algorithm 4 supplies its own
# (RPCA-derived) candidates; only the generic multi-object association logic is
# reused, not any part of Algorithm 1's detection.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bubble_detector import NearestNeighborTracker

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False


# ─────────────────────────────────────────────────────────────────────────────
# CORE SOLVER: Robust PCA via Inexact ALM  (INHERENTLY SERIAL -- see module docstring)
# ─────────────────────────────────────────────────────────────────────────────

def _soft_threshold(X, tau):
    """Elementwise soft thresholding: shrink toward zero by tau, clamp at zero."""
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)


def _singular_value_threshold(X, tau, k):
    """
    Singular value thresholding via TRUNCATED SVD.

    Full SVD on a (269000 x 500) matrix is computationally hopeless. Because the
    background is genuinely low-rank (a nearly-static tube), only the top few
    singular values matter, so we compute just the top k with scipy's svds.
    This is the single change that makes RPCA tractable here at all.
    """
    k = max(1, min(k, min(X.shape) - 1))
    U, s, Vt = svds(X, k=k)
    s_thresh = np.maximum(s - tau, 0.0)
    keep = s_thresh > 0
    if not np.any(keep):
        return np.zeros_like(X), 0
    return (U[:, keep] * s_thresh[keep]) @ Vt[keep, :], int(keep.sum())


def rpca_ialm(D, lam=None, mu=None, rho=1.5, tol=1e-6, max_iter=60, svd_k=10,
              verbose=False):
    """
    Solve  D = L + S  by Inexact Augmented Lagrange Multiplier.

    THIS LOOP IS INHERENTLY SERIAL -- each iteration depends on the previous
    iteration's L, S and Y. It is deliberately left unparallelized.

    Args:
        D        : data matrix, shape (pixels, frames)
        lam      : sparsity weight. Default 1/sqrt(max(D.shape)) is the standard
                   theoretical choice from Candes et al. Larger lam -> sparser S
                   (less is attributed to "bubble"); smaller lam -> denser S.
        mu, rho  : ALM penalty parameter and its growth rate per iteration
        tol      : convergence threshold on relative reconstruction error
        max_iter : hard cap on iterations
        svd_k    : how many singular values to compute per iteration (truncated SVD)

    Returns: (L, S, info_dict)
    """
    D = np.asarray(D, dtype=np.float32)
    m, n = D.shape

    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))

    norm_D = np.linalg.norm(D, 'fro')
    if norm_D == 0:
        return np.zeros_like(D), np.zeros_like(D), {"iterations": 0, "converged": True,
                                                     "final_error": 0.0, "final_rank": 0}

    if mu is None:
        mu = 1.25 / (np.linalg.norm(D, 2) if min(m, n) < 2 else
                     svds(D, k=1, return_singular_vectors=False)[0])

    L = np.zeros_like(D)
    S = np.zeros_like(D)
    Y = np.zeros_like(D)

    # MEMORY-CRITICAL: keep the scalars float32 too.
    #
    # mu, rho and lam arrive as plain Python floats (i.e. float64). NumPy's
    # promotion rules mean float32_array * python_float -> float64_array, so
    # expressions like `Y + mu * R` silently upcast the whole matrix back to
    # float64 -- doubling memory on EVERY iteration despite D being float32.
    #
    # This was not merely wasteful: it caused an out-of-memory crash in the
    # parallel path, where ~32 batches are resident at once and the doubling is
    # multiplied 32-fold. Casting the scalars to float32 keeps every intermediate
    # in float32 and roughly halves peak memory per worker.
    mu = np.float32(mu)
    rho = np.float32(rho)
    lam = np.float32(lam)

    converged = False
    err = None
    rank = 0
    it = 0

    for it in range(1, max_iter + 1):
        # --- L step: singular value thresholding (the expensive part) ---
        L, rank = _singular_value_threshold(D - S + Y / mu, np.float32(1.0) / mu, svd_k)
        L = L.astype(np.float32, copy=False)
        # --- S step: soft thresholding ---
        S = _soft_threshold(D - L + Y / mu, lam / mu).astype(np.float32, copy=False)
        # --- multiplier + penalty update ---
        R = D - L - S
        Y = (Y + mu * R).astype(np.float32, copy=False)
        mu *= rho

        err = np.linalg.norm(R, 'fro') / norm_D
        if verbose:
            print(f"    iter {it:3d}  rel_err={err:.3e}  rank(L)={rank}")
        if err < tol:
            converged = True
            break

    return L, S, {"iterations": it, "converged": converged,
                  "final_error": float(err) if err is not None else None,
                  "final_rank": int(rank)}


# ─────────────────────────────────────────────────────────────────────────────
# FRAME LOADING + BATCH PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def _load_batch(video_path, start_frame, end_frame, roi, downsample_factor=1):
    """Read a contiguous block of frames, crop to ROI, grayscale, optionally shrink."""
    x, y, w, h = roi
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []
    for _ in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret:
            break
        roi_frame = frame[y:y + h, x:x + w]
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        if downsample_factor > 1:
            gray = cv2.resize(gray, (gray.shape[1] // downsample_factor,
                                     gray.shape[0] // downsample_factor),
                              interpolation=cv2.INTER_AREA)
        frames.append(gray.astype(np.float32).ravel())
    cap.release()

    if not frames:
        return None, (0, 0)
    # columns = frames, rows = pixels
    D = np.stack(frames, axis=1)
    shape_hw = (gray.shape[0], gray.shape[1])
    return D, shape_hw


def _find_bubble_candidates(S_col, shape_hw, downsample_factor=1, roi_y_offset=0,
                            min_zscore=3.5, min_separation_rows=10, max_peaks=6):
    """
    Extract ALL plausible bubble positions from one frame's sparse component.

    WHY MULTI-PEAK (this replaced a simpler single-argmax version):
        Diagnostic testing on real footage showed that a single global argmax is
        unusable, because these videos routinely have TWO OR MORE bubbles in the
        tube simultaneously. The energy profile then contains several distinct,
        well-separated clusters of comparable height, and argmax flips between
        them at random from frame to frame -- producing a meaningless trajectory.

        Importantly, the diagnostic also showed the clusters themselves are CLEAN:
        energy decays smoothly across adjacent rows around each peak. So the
        signal is good; the problem is purely one of ASSOCIATION (which peak is
        "my" bubble), not of detection quality.

        This function therefore returns every candidate, and leaves the choice to
        a tracker -- exactly the same division of labour Algorithm 1 uses between
        its contour detector and its nearest-neighbour tracker.

    THRESHOLD FIX (this replaced a fixed fraction-of-total-energy cutoff):
        The original version required a peak's energy to exceed a fixed fraction
        (e.g. 0.008) of the WHOLE column's total energy. This silently breaks on
        taller ROIs: the same physical bubble signal gets diluted across more
        rows, so its share of the column total shrinks even though the bubble is
        just as visible. This was confirmed directly -- on a 477-row ROI the
        fixed threshold gave ~75% detection; on a 1078-row ROI (same method, a
        taller tube) it gave 1.5% detection, purely from this scaling mismatch.

        The fix uses a LOCAL, self-calibrating significance test instead: is this
        row's energy a genuine statistical outlier relative to the row-to-row
        noise floor of THIS frame, measured robustly via median + MAD (median
        absolute deviation)? This scales correctly with tube height automatically,
        with no per-video constant to tune.

    Returns: list of (pixel_y_fullframe, energy_fraction), strongest first.
    """
    h, w = shape_hw
    prof = np.abs(S_col.reshape(h, w)).sum(axis=1)
    total = prof.sum()
    if total <= 0:
        return []

    prof_norm = prof / total

    med = np.median(prof)
    mad = np.median(np.abs(prof - med))
    # 1.4826 makes MAD a consistent estimator of standard deviation for
    # approximately-normal noise; +1e-9 guards against a perfectly flat profile
    robust_sigma = 1.4826 * mad + 1e-9


    # Greedy non-maximum suppression: repeatedly take the strongest remaining row,
    # then suppress its neighbourhood so we don't return the same cluster twice.
    # Stop when the strongest remaining row is no longer a statistically
    # significant outlier (z-score below min_zscore) -- this is what replaces
    # the old fixed-fraction cutoff, and scales correctly with tube height.
    candidates = []
    working = prof.copy()
    for _ in range(max_peaks):
        idx = int(np.argmax(working))
        z = (float(working[idx]) - med) / robust_sigma
        if z < min_zscore:
            break
        pixel_y_local = idx * downsample_factor
        candidates.append((float(pixel_y_local + roi_y_offset), float(prof_norm[idx])))
        lo = max(0, idx - min_separation_rows)
        hi = min(h, idx + min_separation_rows + 1)
        working[lo:hi] = med  # suppress to baseline, not zero, so MAD stats stay valid

    return candidates


def _bubble_position_from_S(S_col, shape_hw, downsample_factor=1, roi_y_offset=0,
                            min_energy=1e-3):
    """
    Single strongest position (legacy / diagnostic helper).

    Retained because the diagnostic script uses it, but NOT used by the main
    pipeline -- see _find_bubble_candidates() above for why single-argmax is
    inadequate on multi-bubble footage.
    """
    cands = _find_bubble_candidates(S_col, shape_hw, downsample_factor,
                                    roi_y_offset, min_peak_frac=min_energy, max_peaks=1)
    if not cands:
        return None, 0.0
    return cands[0]


def _process_batch(args):
    """
    Worker: load one batch, run RPCA on it, extract per-frame bubble candidates,
    and associate them across frames with a nearest-neighbour tracker.

    This is the unit of PARALLEL work. Each batch is fully independent -- it opens
    its own VideoCapture and solves its own matrix, sharing nothing with any other
    batch. (cv2 capture objects cannot be shared across processes anyway.)

    WHY A TRACKER IS NEEDED HERE:
    RPCA answers "which pixels changed", not "which bubble is which". On real
    footage two bubbles are frequently in the tube simultaneously, producing two
    comparable energy clusters per frame. Taking the strongest one makes the
    reported position jump between bubbles. The tracker resolves this the same
    way Algorithm 1 does -- predict where the tracked bubble should be, gate the
    candidates, match the nearest -- so the DETECTION philosophy stays RPCA while
    the (generic, detector-agnostic) association problem is solved by a
    well-tested existing component.

    Tracker state does NOT cross batch boundaries: each batch starts a fresh
    tracker, so a batch is genuinely independent and parallel-safe. Runs that
    straddle a batch edge are simply split into two runs, which the flow-rate
    stage handles naturally.
    """
    (video_path, start_frame, end_frame, roi, downsample_factor,
     lam, max_iter, svd_k, fps, roi_y_offset, max_gate_px, max_lost_frames) = args

    D, shape_hw = _load_batch(video_path, start_frame, end_frame, roi, downsample_factor)
    if D is None:
        return start_frame, [], {}

    L, S, info = rpca_ialm(D, lam=lam, max_iter=max_iter, svd_k=svd_k)

    tracker = NearestNeighborTracker(max_gate_px=max_gate_px,
                                     max_lost_frames=max_lost_frames)

    records = []
    for j in range(S.shape[1]):
        frame_idx = start_frame + j
        raw_candidates = _find_bubble_candidates(
            S[:, j], shape_hw, downsample_factor, roi_y_offset)
        n_cand = len(raw_candidates)

        # Adapt to the tracker's (x, y, area) format. RPCA's row-energy profile is
        # a purely VERTICAL signal -- there is no meaningful horizontal position --
        # so x is held constant at the tube's centre. This makes the tracker's 2-D
        # distance gate behave as a pure vertical gate, which is what we want here.
        # "area" is filled with the peak's energy fraction, which serves the same
        # role: a strength score used to pick an initial target.
        const_x = (shape_hw[1] * downsample_factor) / 2.0
        candidates = [(const_x, pixel_y, energy) for (pixel_y, energy) in raw_candidates]

        track_id, mx, my, detected = tracker.update(candidates)

        records.append({
            "frame_idx": frame_idx,
            "timestamp_sec": frame_idx / fps if fps else None,
            "track_id": (f"{start_frame}_{track_id}" if track_id is not None else None),
            "pixel_y": my,
            "num_candidates": n_cand,
            "detected": bool(detected),
        })

    return start_frame, records, info


# ─────────────────────────────────────────────────────────────────────────────
# FULL ALGORITHM 4 PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_algorithm4(video_path, roi, calibration, use_parallel=False,
                   batch_size=500, downsample_factor=1, lam=None,
                   max_iter=40, svd_k=10, num_workers=None, show_progress=True,
                   max_frames=None, max_gate_px=40, max_lost_frames=25):
    """
    Full Algorithm 4 run.

    Args:
        use_parallel      : distribute BATCHES across processes (the parallelizable
                            layer). The ALM loop inside each batch stays serial.
        batch_size        : frames per RPCA problem. Controls memory directly.
        downsample_factor : 1 = full resolution, 2 = half in each dimension
                            (4x less memory, 4x faster, slight precision loss).
        max_frames        : optional cap, useful for quick tests on long videos.

    Returns a DataFrame: frame_idx, timestamp_sec, pixel_y, volume_ml,
    sparse_energy, detected.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if max_frames is not None:
        total_frames = min(total_frames, max_frames)

    roi_y_offset = roi[1]  # so pixel_y comes out in FULL-FRAME coords, matching calibration

    jobs = []
    start = 0
    while start < total_frames:
        end = min(start + batch_size, total_frames)
        jobs.append((str(video_path), start, end, roi, downsample_factor,
                     lam, max_iter, svd_k, fps, roi_y_offset,
                     max_gate_px, max_lost_frames))
        start = end

    mode = "PARALLEL" if use_parallel else "SERIAL"
    if show_progress:
        print(f"\n[Algorithm 4] RPCA over {total_frames} frames "
              f"in {len(jobs)} batches of {batch_size} ({mode}, "
              f"downsample={downsample_factor}x)")

    t0 = time.perf_counter()
    results = []

    if use_parallel:
        if num_workers is None:
            # MEMORY-AWARE CAP: unlike Algorithm 2 (where each parallel unit was a
            # cheap row-averaging pass), every RPCA worker holds D, L, S, Y and
            # several temporaries simultaneously -- easily 1 GB+ per worker on a
            # large ROI. Spawning one worker per logical core (e.g. 32) can
            # therefore exhaust RAM outright, which is exactly what happened in
            # testing on a 230x1080 ROI.
            #
            # Estimate per-worker cost from the actual matrix size and cap workers
            # so total usage stays within a conservative share of free memory.
            px_per_frame = ((roi[3] // downsample_factor) *
                            (roi[2] // downsample_factor))
            # 4 bytes (float32) x ~6 resident matrices, with headroom
            bytes_per_worker = px_per_frame * batch_size * 4 * 6
            try:
                import psutil
                available = psutil.virtual_memory().available
            except Exception:
                available = 8 * 1024 ** 3  # conservative fallback: assume 8 GB free
            mem_cap = max(1, int((available * 0.6) // max(1, bytes_per_worker)))
            num_workers = max(1, min(cpu_count(), mem_cap, len(jobs)))
            if show_progress:
                print(f"[Algorithm 4] Using {num_workers} workers "
                      f"(~{bytes_per_worker/1024**2:.0f} MB each; "
                      f"memory-capped from {cpu_count()} cores)")
        with Pool(processes=num_workers) as pool:
            iterator = pool.imap(_process_batch, jobs)
            if show_progress and _HAS_TQDM:
                iterator = tqdm(iterator, total=len(jobs),
                                desc=f"RPCA ({num_workers} procs)",
                                unit="batch", ncols=80, leave=True)
            for r in iterator:
                results.append(r)
    else:
        iterator = jobs
        if show_progress and _HAS_TQDM:
            iterator = tqdm(jobs, desc="RPCA (serial)     ",
                            unit="batch", ncols=80, leave=True)
        for job in iterator:
            results.append(_process_batch(job))

    t1 = time.perf_counter()

    # Reassemble in frame order
    results.sort(key=lambda r: r[0])
    all_records = []
    infos = []
    for _, records, info in results:
        all_records.extend(records)
        if info:
            infos.append(info)

    df = pd.DataFrame(all_records)

    # pixel -> volume, using the SAME calibration mapping as every other algorithm
    slope = calibration["slope_ml_per_px"]
    intercept = calibration["intercept_ml"]
    df["volume_ml"] = np.where(df["detected"], slope * df["pixel_y"] + intercept, np.nan)

    if show_progress:
        n_det = int(df["detected"].sum())
        mean_iters = np.mean([i["iterations"] for i in infos]) if infos else float("nan")
        mean_rank = np.mean([i["final_rank"] for i in infos]) if infos else float("nan")
        print(f"[Algorithm 4] Done in {t1 - t0:.2f}s -- "
              f"{n_det}/{len(df)} frames with a detection ({100*n_det/max(1,len(df)):.1f}%)")
        print(f"[Algorithm 4] Mean ALM iterations/batch: {mean_iters:.1f} | "
              f"mean rank(L): {mean_rank:.1f}")

    return df


def compute_flow_rate_from_positions(df, min_run_frames=50, r2_threshold=0.9):
    """
    Convert the per-frame position series into flow rates.

    Deliberately mirrors Algorithm 1's approach (segment into runs, fit
    volume-vs-time by least squares, keep the slope, filter by R-squared) so the
    two algorithms' flow-rate numbers are directly comparable and any difference
    is attributable to DETECTION, not to different downstream maths.
    """
    det = df[df["detected"] & df["volume_ml"].notna() & df["track_id"].notna()].copy()
    if det.empty:
        return pd.DataFrame()

    # Split into runs by TRACK_ID, not by frame_idx gaps.
    #
    # WHY THIS CHANGED: the original version grouped by contiguous frame_idx
    # (i.e. "did detection ever fail?"). That was fine while detection was
    # spotty, but once the tracker started detecting every single frame
    # (100% detection, zero gaps), the ENTIRE video collapsed into one "run" --
    # even though the tracker actually switched between ~70+ different physical
    # bubbles along the way (a fresh tracker starts every batch, and can also
    # re-acquire a new bubble within a batch). Fitting one straight line across
    # many different bubbles' sawtooth-like rises gave a near-zero net slope
    # and R^2 close to 0 -- not a detection failure, a SEGMENTATION failure.
    #
    # track_id already encodes "{batch_start_frame}_{tracker's own track number}",
    # so grouping by it directly gives exactly the boundaries we want: a new
    # run starts whenever the tracker (correctly) decided this is a different
    # bubble, with no separate gap-detection heuristic needed.
    det = det.sort_values("frame_idx")

    rows = []
    for track_id, g in det.groupby("track_id"):
        if len(g) < min_run_frames:
            continue
        t = g["timestamp_sec"].values
        v = g["volume_ml"].values
        A = np.vstack([t, np.ones_like(t)]).T
        m, c = np.linalg.lstsq(A, v, rcond=None)[0]
        v_pred = m * t + c
        ss_res = np.sum((v - v_pred) ** 2)
        ss_tot = np.sum((v - v.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        rows.append({
            "track_id": track_id,
            "num_frames": len(g),
            "start_time_sec": float(t.min()),
            "end_time_sec": float(t.max()),
            "duration_sec": float(t.max() - t.min()),
            "flow_rate_ml_per_min": float(abs(m) * 60),
            "r_squared": float(r2),
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        clean = out[out["r_squared"] >= r2_threshold]
        use = clean if len(clean) else out
        print(f"[Algorithm 4] {len(out)} runs found, {len(clean)} passed R^2>={r2_threshold}")
        print(f"[Algorithm 4] Median flow rate: "
              f"{use['flow_rate_ml_per_min'].median():.1f} mL/min")
    return out


def load_calibration(video_filename, save_dir="data/calibration"):
    path = Path(save_dir) / f"{Path(video_filename).stem}_calibration.json"
    if not path.exists():
        raise FileNotFoundError(f"No calibration found for {video_filename} at {path}")
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    print("This file (algorithm4_rpca.py) is a LIBRARY module -- it is not meant to")
    print("be run directly, and has no video/ROI/calibration of its own.")
    print()
    print("To run Algorithm 4 on a video:")
    print("  -> use src/run_algo4.py            (interactive, one video at a time)")
    print("  -> use src/run_algo4_profiling.py  (profiling: serial vs parallel batches)")