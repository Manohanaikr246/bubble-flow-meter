# Track Report — `bubble_flow_meter` repository

Compiled by reading source, git history, logs, and profiling artifacts in this repo directly (no numbers invented). Where a shared-schema field isn't natively produced, it's marked as derived (with the derivation shown) or "not measured." This revision cross-checks against the working-tree state as of 2026-08-24, including uncommitted changes not yet in the last commit.

---

## 1. Identity

This repo is **not a single algorithm** — it's the umbrella project ("Bubble Flow Meter") that hosts multiple candidate algorithms for the same measurement task, developed for cross-algorithm comparison. Per `report/README.md`'s own status table:

| # | Algorithm | Status |
|---|---|---|
| 1 | Background subtraction (MOG2) + nearest-neighbor tracking | **Complete, incl. profiling** |
| 2 | Space-time image (kymograph) | Implemented, **not yet profiled** |
| 3 | Optical flow (Farneback) | Planned (no code found) |
| 4 | FFT / frequency-domain | Planned (no code found) |
| oracle | Gradient + sub-pixel edge detection | Planned (no code found) |

So "this track" = two working algorithms at different maturity levels, not one. Everything below is scoped per-algorithm.

**Physical quantity measured:** volumetric gas flow rate (mL/min) through a graduated bubble-flow-meter tube, from video of a soap-film bubble rising through it — replacing manual stopwatch timing.

**Algorithm 1 — core technique:** adaptive background subtraction (`cv2.createBackgroundSubtractorMOG2`) to detect the moving bubble as a foreground blob each frame, plus a hand-written nearest-neighbor tracker (linear/constant-velocity extrapolation + gated nearest-match) to maintain bubble identity frame-to-frame and re-acquire a new track when one bubble exits and another appears.

**Algorithm 2 — core technique:** space-time image ("kymograph"). Each frame's ROI is collapsed to a single column (row-wise pixel-intensity mean); columns are stacked across all frames into one 2D image (time × tube-position). A rising bubble appears as a diagonal streak; Canny edges + probabilistic Hough transform (`cv2.HoughLinesP`) extract streak slopes, which convert directly to velocity → flow rate. No per-frame blob detection/tracking at all.

---

## 2. Pipeline stages

### Algorithm 1 (`src/bubble_detector.py`, `src/flow_calculator.py`)

| Stage | What it does | Library/technique | Cross-frame state? |
|---|---|---|---|
| Calibration (one-time, offline, per video) | Click 2 known tick marks on a single reference frame → linear pixel-y→volume map | OpenCV mouse callback + linear algebra (`calibration.py`) | Frame-independent (runs once, not in the per-frame loop) |
| ROI selection (one-time, per run) | Interactive `cv2.selectROI` over the reference frame → `(x, y, w, h)` box around the tube | `select_roi()`, `bubble_detector.py:27-42` | Frame-independent (runs once before the loop) |
| Frame read/decode | `cap.read()` pulls next frame | `cv2.VideoCapture` | Sequential by construction (codec inter-frame dependency), but each decoded frame's *pixels* don't feed downstream stages' cross-frame logic |
| ROI crop + grayscale + blur | Crop to tube region, convert to gray, `GaussianBlur(5,5)` | OpenCV per-pixel ops | **Frame-independent** — depends only on this frame's own pixels |
| Background subtraction | `backSub.apply(gray_roi)` — foreground mask vs. running statistical background model | `cv2.BackgroundSubtractorMOG2` (`history=300`) | **Cross-frame state.** MOG2 maintains and updates a running per-pixel Gaussian-mixture background model; frame N's mask depends on the model built from frames 1..N-1. This is the single biggest reason the outer loop can't be frame-parallelized. |
| Morphological open/close | Clean the foreground mask | `cv2.morphologyEx` | Frame-independent (operates only on that frame's own mask) |
| Contour + centroid extraction | Find blobs, filter by area, compute centroids | `cv2.findContours`, `cv2.moments` | Frame-independent |
| Tracking | Predict next position (constant-velocity extrapolation from last position/velocity), gate-match nearest candidate, update velocity, or count as lost | `NearestNeighborTracker` (hand-written, `bubble_detector.py:45-123`) | **Cross-frame state.** `last_x`, `last_y`, `velocity_y`, `lost_count`, and `track_id` are all carried forward from the previous frame's result — an explicit, deliberate sequential dependency. |
| Flow-rate fit (post-hoc, batch) | Per completed track: linear regression of volume vs. time; slope = flow rate | `numpy.linalg.lstsq` (`flow_calculator.py`) | Operates on one track's *full* frame history at once — not per-frame, but also not embarrassingly parallel per-frame (it needs the whole track). Parallelizable *across different tracks*, though there's typically only a handful of tracks per video so the payoff would be small. |

**Bottom line:** MOG2's running background model + the tracker's velocity state make Algorithm 1's outer per-frame loop inherently sequential. This is stated explicitly in the algorithm's own report (`report/Algorithm_1_Report.md` §9).

### Algorithm 2 (`src/algorithm2_kymograph/algorithm2_kymograph.py`)

| Stage | What it does | Library/technique | Cross-frame state? |
|---|---|---|---|
| Stage 1 — build kymograph column | Crop ROI, grayscale, row-wise mean → one column per frame | OpenCV per-pixel ops (`_process_frame_batch` / `build_kymograph_serial`) | **Frame-independent by design** — the module docstring calls this out explicitly as "embarrassingly parallel," and it's the one stage in the whole repo with real multiprocessing behind it. |
| Stage 2 — streak detection | Row-median background subtraction, Canny edges, probabilistic Hough transform over the **entire assembled** kymograph image, slope→flow-rate conversion | `cv2.Canny`, `cv2.HoughLinesP` (`detect_streaks`) | **Whole-image global operation** — needs the fully assembled kymograph (all frames stacked) before it can run at all, so it's not frame-parallelizable and is left serial by design, not by omission. |

---

## 3. Data flow / I/O contract

**Input:**
- Video: `.mp4`/`.MP4`, two sources (`data/raw_videos/camera/`, `data/raw_videos/phone/`). Resolution/fps vary by clip — measured directly (not assumed) for the two videos actually profiled:
  - `5000 ml fast.mp4`: 848×478, 24.997 fps, 7,536 frames
  - `MVI_3235.MP4`: 1920×1080, 25.0 fps, 15,675 frames
- Pre-conditions: a **reference frame** per video (for tick-mark + ROI selection) and a **calibration JSON** (2 clicked tick marks + their known mL values) must exist before either algorithm can run on a video. No camera intrinsics/distortion calibration is used — calibration is purely the tube's own printed graduation marks (`calibration.py`).
- Fixed-frame/lighting assumptions: not enforced in code, but MOG2's background model assumes a largely static camera and background between frames (typical assumption for background subtraction).
- Reference-frame naming: `run_algo2.py` now resolves each video's reference frame automatically via `find_reference_frame()` (`run_algo2.py:16-40`) — tries `<video_stem>_ref.jpg` in `data/calibration/`, falls back to the sole `*_ref.jpg` present if exactly one exists, else raises rather than guessing. This tightened up an earlier inconsistency in the data: `data/calibration/Camera_sample1_ref.jpg` has been removed from the working tree and replaced with `data/calibration/5000 ml fast_ref.jpg`, i.e. renamed to match the video it actually belongs to.

**Output:**
- Algorithm 1:
  - `results/logs/<video>_tracks.csv` — per-frame: `frame_idx, timestamp_sec, track_id, centroid_x, centroid_y, num_candidates_this_frame, detected`. Measured size: ~172 KB (MVI_3226, 4,672 frames) to ~444 KB (`5000 ml fast`, 7,536 frames). Schema is stable — `results/logs/MVI_3226_tracks.csv` has been regenerated (uncommitted) since the last commit with different centroid values (MOG2 is stochastic and/or ROI was re-selected interactively), but the column layout and row count (4,705 rows incl. header) are unchanged.
  - `results/logs/<video>_flow_rates.csv` — **per-track, not per-frame**: `track_id, num_frames, start_time_sec, end_time_sec, duration_sec, start_volume_ml, end_volume_ml, volume_change_ml, flow_rate_ml_per_sec, flow_rate_ml_per_min, r_squared`. Units: mL/sec and mL/min explicit in column names.
- Algorithm 2:
  - `results/algorithm2/logs/<video>_streaks.csv` — **per detected streak** (not per-frame or per-track): `x1_frame, y1_px, x2_frame, y2_px, px_per_frame, flow_rate_ml_per_sec, flow_rate_ml_per_min, streak_length_frames`. Measured: 493 streaks for `5000 ml fast.mp4` (494 lines incl. header, confirmed current).
  - Debug kymograph image: `results/algorithm2/plots/kymograph_5000mlfast.png`, measured 1,342,957 bytes (~1.28 MB), confirmed current.

**Intermediate artifacts on disk:**
- `data/calibration/*_calibration.json` — tiny, one per video.
- `data/extracted_frames/` — full per-frame JPG dumps for debugging (6 subfolders present). Measured total: **17 GB**.
- `data/raw_videos/` — measured total: **9.5 GB**.
- `results/` (logs + profiling CSVs + cProfile text dumps + plots) — measured total: **6.3 MB**, small.
- `results/profiling/*_timeseries.csv` + `*_cprofile.txt` per profiling run (Algorithm 1 only — see §6). `results/algorithm2/profiling/` exists as a directory but is still **empty** (confirmed directly, `find results/algorithm2 -type f` returns only `logs/` and `plots/` files) — the parallel/profiling path for Algorithm 2 remains unrun.

---

## 4. Current parallelization state

**Actually implemented as parallel, with the real mechanism:**
- Algorithm 2 Stage 1 only: `multiprocessing.Pool` (`build_kymograph_parallel`, `algorithm2_kymograph.py:99-141`) splits the video's frames into contiguous batches (`frames_per_batch = total_frames // (num_workers * 4)`), each worker opens **its own** `cv2.VideoCapture` on the same file and processes its batch independently, results are reassembled in frame order. This is genuine process-level parallelism. **However**, it is still not the code path actually run in the repo's current entry point: `src/run_algo2.py` calls `run_algorithm2(..., use_parallel=False)` (confirmed unchanged in the current uncommitted version of the file), and `results/algorithm2/profiling/` is still empty — this parallel path has never been measured with the profiling harness. Its speedup is an untested design claim in the module docstring, not a result.
- Algorithm 1: **no explicit parallel code was written.** All observed multi-core activity (CPU% of 640–720% average, up to ~1,620% peak — see §6) comes from OpenCV's own internal per-function threading, confirmed directly: `cv2.getNumThreads()` on this machine defaults to **32** (== logical core count), and `cv2.getBuildInformation()` reports `Parallel framework: Concurrency` (Windows Concurrency Runtime), not TBB/OpenMP/CUDA. So `MOG2.apply`, `morphologyEx`, etc. parallelize internally without any code in this repo requesting it.

**Deliberately kept serial, and why:**
- Algorithm 1's outer per-frame loop — because MOG2's background model and the tracker's velocity state are cross-frame-dependent (§2). Explicitly stated in `report/Algorithm_1_Report.md` §9: "no forced parallelization was applied" per the (external) project brief's guidance that inherently-serial computation should stay serial.
- Algorithm 2 Stage 2 (streak detection) — needs the fully assembled kymograph image at once; not a per-frame operation to parallelize.

**Measured speedup (Algorithm 1 only — from `results/profiling/summary.csv`, using the most recent clean-run pair per video, 2026-08-07 session; re-verified directly against the current file, unchanged since the last commit):**

| Video | Serial (`cv2.setNumThreads(1)`) | Parallel (default) | speedup = t_serial / t_parallel | efficiency = speedup / cores_used* |
|---|---|---|---|---|
| `5000 ml fast.mp4` (7,536 frames) | 9.937 s | 11.575 s | **0.86×** (parallel is *slower*) | n/a (negative speedup) |
| `MVI_3235.MP4` (15,675 frames) | 90.128 s | 77.058 s | **1.17×** | ~7.1 cores used (714.3% avg CPU / 100) → efficiency ≈ **16.4%** |

*cores_used estimated as `avg_cpu_percent / 100`, per `profiler.compute_speedup()`'s own convention. `report/Algorithm_1_Report.md` reports the same qualitative result across 3 independent runs of MVI_3235 (speedup range 1.17–1.19×, efficiency ~16.8%) as a reproducibility check.

Algorithm 2's speedup: **not measured** — no profiling run exists for either the serial or parallel path of Algorithm 2.

**Caveat on the "serial" baseline itself:** `cv2.setNumThreads(1)` only restricts OpenCV's own thread pool. It does **not** fully serialize the process — the singlethread runs still show a peak thread count of 78 (not 1), because FFmpeg/media-decode threads persist regardless. This is documented in `report/Algorithm_1_Report.md` §10 as a known limitation of the comparison, not something inferred here.

---

## 5. Dependencies & runtime

- **Language/runtime:** Python 3.14.6 (measured via `python --version` in the project's `.venv`).
- **Key libraries, as actually installed in `.venv` (measured via `pip list`, not read from `requirements.txt` minimums):**

| Package | Installed | `requirements.txt` says |
|---|---|---|
| opencv-python | 5.0.0.93 | `>=4.8.0` |
| numpy | 2.5.1 | `>=1.24.0` |
| pandas | 3.0.5 | `>=2.0.0` |
| scipy | 1.18.0 | `>=1.10.0` |
| matplotlib | 3.11.1 | `>=3.7.0` |
| psutil | 7.2.2 | `>=5.9.0` |
| tqdm | 4.70.0 | `>=4.65.0` |
| filterpy | 1.4.5 | `>=1.4.5` (listed as "planned enhancement... not yet used" — confirmed: no import of `filterpy`/`KalmanFilter` anywhere in `src/`) |

  Flag for unification: `requirements.txt` pins are floor-only (`>=`), and the actually-installed versions are substantially newer major versions than the floors in several cases (opencv 4.x→5.x, numpy 1.x→2.x, pandas 2.x→3.x). If another track pins tighter, behavior/performance comparisons could be confounded by library version drift, not algorithm differences.

- **GPU:** Not required, not used, not available in this environment. Confirmed by absence of any `torch`/CUDA package or import anywhere in `src/` (re-checked directly: no matches for `torch` or `cuda` in any source file), and directly by `cv2.getBuildInformation()` showing no CUDA lines in this OpenCV build. All processing is CPU-only; nothing in the code path would fail without a GPU (there's no GPU code path to degrade from).
- **OS assumptions:** Interactive scripts (`calibration.py`, `bubble_detector.py` ROI selection, and now `run_algo2.py` too via its `select_roi()` call) use `cv2.imshow`/`cv2.selectROI`, which need a display — not headless-safe as written. Algorithm 2's docstring explicitly flags a Windows-specific concern: multiprocessing entry points are guarded under `if __name__ == "__main__":`, "required on Windows to avoid runaway process spawning" (spawn start method). The profiling numbers themselves were measured on Windows (`platform.platform()` = `Windows-11-10.0.26200-SP0`) — cross-platform numbers aren't available here.

---

## 6. Measured performance profile

**Is a profiler actually used?** Yes for Algorithm 1 — a real custom harness (`src/profiler.py`: `ResourceMonitor` background thread sampling `psutil` CPU%/memory/thread-count every 0.2 s, plus `cProfile` in a separate run) with 28 recorded runs in `results/profiling/summary.csv` spanning 2026-08-04 through 2026-08-07 (unchanged since last commit — no new profiling runs recorded). For Algorithm 2: **no profiling runs exist at all** (`results/algorithm2/profiling/` is empty, re-confirmed) — noting explicitly rather than glossing over it.

**The shared schema from the project-wide note has not been adopted here.** `profiler.py` emits its own, differently-named/differently-unitted schema (`algo_name, run_label, timestamp, total_time_sec, avg_cpu_percent, peak_cpu_percent, avg_memory_mb, peak_memory_mb, peak_thread_count, num_logical_cores, num_physical_cores, platform, ...`). Below is a **manual mapping** of the most recent Algorithm 1 clean run per video into the shared schema — this is a reformatting done for this report, not something the repo produces natively:

```json
// 5000 ml fast.mp4 — run 20260807_103638 (clean, no cProfile)
{
  "track_name": "Algorithm 1 - MOG2 background subtraction + NN tracker",
  "video": "5000 ml fast.mp4",
  "total_wall_clock_seconds": 11.575,
  "cpu_percent_mean": 639.6,   // NOTE: not 0-100 normalized -- see caveat below
  "cpu_percent_peak": 1356.7,
  "memory_mb_mean": 144.47,
  "memory_mb_peak": 147.79,
  "gpu_utilization_percent_mean": null,   // not measured -- no GPU code path exists
  "gpu_vram_mb_peak": null,               // not measured -- no GPU code path exists
  "thread_count_peak": 109,
  "frames_processed": 7536,               // DERIVED: cross-referenced from video frame_count via frame_extractor.get_video_info(), not emitted by profiler.py itself
  "fps_effective": 651.2,                 // DERIVED: 7536 / 11.575, not emitted by profiler.py itself
  "hardware": {
    "cpu_model": "AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD",  // raw platform.processor() string; not resolved to a marketing name -- not measured beyond this
    "gpu_model": null,      // no GPU in use
    "ram_total_gb": 31.2    // measured on this machine now via psutil; consistent with summary.csv's recorded 32 logical/16 physical cores and platform string, so very likely the same machine as the historical runs, but not independently provable from the CSV alone
  }
}
```

```json
// MVI_3235.MP4 — run 20260807_103739 (clean, no cProfile)
{
  "track_name": "Algorithm 1 - MOG2 background subtraction + NN tracker",
  "video": "MVI_3235.MP4",
  "total_wall_clock_seconds": 77.058,
  "cpu_percent_mean": 714.3,
  "cpu_percent_peak": 1616.2,
  "memory_mb_mean": 263.84,
  "memory_mb_peak": 277.16,
  "gpu_utilization_percent_mean": null,
  "gpu_vram_mb_peak": null,
  "thread_count_peak": 110,
  "frames_processed": 15675,   // derived, see above
  "fps_effective": 203.4,      // derived: 15675 / 77.058
  "hardware": { "cpu_model": "AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD", "gpu_model": null, "ram_total_gb": 31.2 }
}
```

**Unit-compatibility flag:** the shared schema's `cpu_percent_mean`/`peak` field name implies a 0–100 normalized value; this repo's numbers are `psutil.Process.cpu_percent()`, which is **percent of one core** and routinely exceeds 100% on multi-core work (up to 1,616% observed = ~16 cores' worth). Any cross-track comparison on this field needs either normalization by core count on both sides, or an explicit units field — as-is, comparing this repo's raw numbers to a track that reports 0–100-normalized values would be silently wrong.

**Peak thread count investigation (checked for oversubscription per project guidance):**
- Measured peak thread count: 109 (short video) / 110 (long video) against a 32-logical-core machine — much higher than core count, worth checking.
- `cv2.getNumThreads()` on this machine defaults to **32** (confirmed directly, not assumed) = exactly the logical core count, via OpenCV's `Concurrency` parallel framework (Windows Concurrency Runtime). That alone accounts for a large chunk of the excess.
- Confirmed the remainder isn't purely OpenCV's pool: forcing `cv2.setNumThreads(1)` (the "singlethread" runs) still shows peak thread count **78**, not close to 1 — so ~78 threads persist from other sources regardless of OpenCV's setting. `report/Algorithm_1_Report.md` §10 attributes this to FFmpeg/video-decode backend threads that `cv2.setNumThreads()` doesn't control, plus the main thread and the profiler's own monitoring thread.
- NumPy/BLAS thread-pool oversubscription (the failure mode that has bitten other tracks in this project) is a **low risk specifically in Algorithm 1's hot loop** — the only NumPy-heavy work (`np.linalg.lstsq` in `flow_calculator.py`) runs post-hoc on small per-track arrays outside the profiled hot loop, not per-frame. It was not separately measured/isolated, so it can't be ruled out as a contributor to the ~78 baseline threads, but the cProfile breakdown (below) shows essentially zero time in NumPy linear-algebra calls during the profiled run, consistent with it not being a major thread-count driver here. Worth checking explicitly if another track's algorithm does per-frame NumPy/BLAS work — no evidence either way was collected for that case.

**Function-level breakdown** (from `results/profiling/algorithm1_blob_tracking_5000mlfast_cprofile_20260807_103650_cprofile.txt`, actual cProfile output, 11.587 s total — the cProfile run's own timing is inflated per the harness's own documentation, so use this file only for the *relative* breakdown, not absolute timing):

| Function | tottime (s) | % of total | Calls |
|---|---|---|---|
| `MOG2.apply` | 5.602 | 48.4% | 7,536 |
| `VideoCapture.read` | 3.416 | 29.5% | 7,537 |
| `morphologyEx` | 0.666 | 5.7% | 15,072 |
| `GaussianBlur` | 0.591 | 5.1% | 7,536 |
| `findContours` | 0.302 | 2.6% | 7,536 |
| `cvtColor` | 0.179 | 1.5% | 7,536 |
| `moments` | 0.099 | 0.9% | 49,038 |

(`report/Algorithm_1_Report.md` rounds these to ~46%/~32%/~7%/~5%/tracking-logic<0.2% from a different run in the same session — consistent with the numbers above within normal run-to-run variance.)

---

## 7. File manifest & entry point

Top-level directory structure (`bubble_flow_meter/`):

```
data/          source videos (raw_videos/), per-video calibration JSON + reference frames (calibration/), debug frame dumps (extracted_frames/, 17 GB, 6 videos worth)
notebooks/     (empty at time of inspection)
report/        Algorithm_1_Report.md, README.md, requirements.txt, Track_Architecture_Report.md (this file)
results/       logs/ (tracks + flow-rate CSVs), profiling/ (Algorithm 1 only), plots/, algorithm2/ (Algorithm 2's own logs/plots/profiling subtree — profiling/ still empty)
src/           all pipeline code (see below)
```

`src/` contents: `calibration.py`, `frame_extractor.py`, `bubble_detector.py` (Algorithm 1 detect+track, also now supplies the shared `select_roi()` used by Algorithm 2's runner), `flow_calculator.py`, `profiler.py`, `run_pipeline.py` (batch driver), `run_profiling_5000mlfast[.py|_singlethread.py]`, `run_profiling_MVI_3235[.py|_singlethread.py]`, `compute_speedup_5000mlfast.py`, `compute_speedup_MVI_3235.py`, `visualize results.py`, `utils.py` (currently **empty**, confirmed: 0 lines), `run_algo2.py` + `algorithm2_kymograph/algorithm2_kymograph.py` (Algorithm 2).

**Entry point actually used to produce the recorded results** (per-video, manual — this is what the profiling data was actually generated with):
```bash
python src/frame_extractor.py      # pulls reference frame
python src/calibration.py          # interactive: click 2 tick marks
python src/bubble_detector.py      # interactive: draw ROI, then detect+track -> tracks.csv
python src/flow_calculator.py      # tracks.csv + calibration -> flow_rates.csv
```
For profiling: `python src/run_profiling_5000mlfast.py`, then `..._singlethread.py`, then `python src/compute_speedup_5000mlfast.py`.

Algorithm 2: `python src/run_algo2.py`. Edit the two `CHANGE`-marked lines at the top of the file (`video_filename`, `video_path`) per video; the reference frame is now located automatically via `find_reference_frame()` rather than hardcoded, and the ROI is drawn interactively each run via the same `select_roi()` tool Algorithm 1 uses (`run_algo2.py:16-70`, updated since the last commit — the ROI used to be a hardcoded tuple, `roi = (352, 1, 111, 477)`, copy-pasted from a specific Algorithm 1 run; that hardcoding has been removed).

**Gap worth flagging:** `run_pipeline.py`'s own docstring describes a no-code-change batch workflow driven by `data/manifest.csv` ("Adding a new video later = adding one row to manifest.csv"), but **no `data/manifest.csv` exists in the repo** (confirmed absent, only individual per-video calibration JSONs exist). So `python src/run_pipeline.py` as documented would not currently run end-to-end — all actual recorded results were produced via the manual per-script flow above, not the batch driver.

**Config/flags that meaningfully change behavior:**
- Algorithm 1: `min_blob_area`, `max_blob_area`, `var_threshold` (MOG2 sensitivity), `history` (MOG2 model window), `max_gate_px` (tracker match radius), `max_lost_frames` (track-loss tolerance) — all hardcoded per-script currently (e.g. `roi = (352, 1, 111, 477)` in `run_profiling_5000mlfast.py`), not read from a config file.
- Algorithm 2: `use_parallel` (bool, defaults `False` in the actual runner), `num_workers`/`frames_per_batch` (multiprocessing tuning), `min_abs_slope`/`max_abs_slope`/`expected_flow_ml_per_min` — the last one is load-bearing: it self-calibrates the noise-rejection slope band, and `run_algo2.py` hardcodes it to `35000` mL/min.

---

## 8. Known bottlenecks / limitations

- **MOG2 + video decode dominate runtime** (48.4% + 29.5% = ~78% of Algorithm 1's time, per §6's cProfile breakdown) — both are library-internal C code, not Python overhead, so there's little further optimization available without changing algorithm or using GPU-accelerated background subtraction.
- **Parallelism is net-negative on short videos.** On the 7,536-frame video, forcing single-thread was *faster* than the default multi-threaded run (0.86× "speedup"). Only the longer 15,675-frame video showed a genuine win (1.17×), because thread-pool coordination overhead is fixed but only amortizes over more work. This means "parallel by default" is not a strictly positive design choice here — it's video-length-dependent.
- **The serial baseline used for speedup math isn't truly serial** — `cv2.setNumThreads(1)` leaves ~78 non-OpenCV threads (video decode backend) running regardless, so measured speedup understates what a genuinely single-threaded implementation would show.
- **~15–16% systematic overestimation bias** in Algorithm 1's flow-rate output vs. independent reference values (documented in `report/Algorithm_1_Report.md` §4/§10); root cause investigated but not conclusively isolated (leading hypothesis: meniscus edge vs. true gas boundary, not a computational bug).
- **MOG2 is stochastic** — track counts vary run-to-run on identical input (45 vs. 47 tracks observed), so both the algorithm's output *and* its profiled workload vary slightly between runs of the same video. Directly re-confirmed this session: the working-tree `results/logs/MVI_3226_tracks.csv` has been regenerated with different centroid values from the last-committed version, same schema and row count.
- **Algorithm 2's parallel path is unvalidated** — implemented (`build_kymograph_parallel`) but never run in the current entry point (`use_parallel=False` hardcoded, re-confirmed against the current file) and never profiled. Its docstring's claim of "a real, larger speedup" is a design expectation, not a measured result. A small robustness fix was made since the last commit (`detect_streaks`, `algorithm2_kymograph.py:199-205`): `cv2.HoughLinesP` output is now reshaped defensively (`np.asarray(l).reshape(-1)[:4]`) instead of assumed to be `l[0]`, to tolerate output-shape differences across OpenCV builds/versions — a compatibility fix, not an algorithmic change.
- **Algorithm 2 needs an a-priori flow-rate guess to tune itself**: `expected_flow_ml_per_min` sets the physically-plausible slope band used to reject noise streaks; without it (or a wrong guess), the fallback is a fixed constant band (`1.0`–`6.0` px/frame) tuned specifically from one video (`5000 ml fast.mp4`) — a generalization risk for other tube capacities/frame rates not yet tested.
- **`run_pipeline.py`'s documented no-code-change batch workflow is currently non-functional** — depends on a `data/manifest.csv` that doesn't exist in the repo (§7).
- **Hardware/session sensitivity:** the report explicitly documents an earlier session showing ~2× slower times attributable to thermal throttling/power management on the same machine — so absolute timing numbers are only trustworthy *within* one controlled session (laptop plugged in, "Best performance" mode, background apps closed), not as portable absolute figures. This machine: 16 physical/32 logical AMD cores, 31.2 GB RAM, Windows 11 — nothing in the code hard-fails without this exact hardware, but the reported ~16% parallel efficiency and 0.86×/1.17× speedup figures are specific to it and shouldn't be assumed to transfer to different core counts.
- **Interactive-only calibration/ROI selection** (`cv2.selectROI`, mouse-click tick selection) means neither algorithm can currently run unattended/headless for a new, uncalibrated video without a display — a potential friction point if the unified benchmark harness runs headless. This got slightly *more* interactive-dependent since the last commit, not less: `run_algo2.py` now calls `select_roi()` (a `cv2.selectROI` window) on every run instead of reading a hardcoded ROI tuple.

---

## 9. Compatibility flags for unification

**Output format vs. a plain (timestamp, flow_rate, units) series:**
- Algorithm 1: not directly that shape. `*_tracks.csv` is per-frame per-position (needs a join against calibration to get volume, and isn't a flow-rate series at all). `*_flow_rates.csv` is closer — one row per *completed track* with `start_time_sec`/`end_time_sec`/`flow_rate_ml_per_min` — but it's one flow-rate value per bubble passage, not a continuous timestamped series. Normalizing would mean emitting one row per track as `(timestamp_sec = end_time_sec, flow_rate_ml_per_min, units="mL/min")` — a straightforward reformat of existing columns, not a redesign.
- Algorithm 2: similarly track/streak-shaped, not frame-shaped — `*_streaks.csv` has `x1_frame`/`x2_frame` (needs conversion via the video's own fps to get wall-clock time; fps isn't stored in this CSV, it lives in the calibration/video metadata) and `flow_rate_ml_per_min` per streak. Same reformat effort as Algorithm 1.
- The shared profiler schema (project note) is **not adopted at all** in this repo — `profiler.py` has its own field names and, more importantly, un-normalized CPU% units (§6). Adopting the shared schema would need a translation wrapper around `profiler.py`'s output, not just a rename.

**Concurrent-access conflicts when reading the same video file as another track:**
- No conflict expected. `cv2.VideoCapture` opens files read-only for decoding; this repo already opens **multiple simultaneous handles on the same video file from different processes** internally (Algorithm 2's `build_kymograph_parallel` spawns one `cv2.VideoCapture` per worker process, all reading the same file concurrently) and that already works, which is direct evidence multi-reader access to the same file is safe here.
- No GPU is used anywhere in this repo, so there's no exclusive-GPU-access contention risk from this track's side.
- No shared mutable resources (no shared memory, no database, no lock files) — every script here is a fully independent process per invocation; nothing here would interfere with another track's process running concurrently on the same machine, aside from ordinary CPU/memory contention (both algorithms are CPU-bound and memory-light: peak measured RSS ~277 MB for the largest recorded run).
