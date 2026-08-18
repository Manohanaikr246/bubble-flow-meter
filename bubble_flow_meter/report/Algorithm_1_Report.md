# Algorithm 1: Background Subtraction + Nearest-Neighbor Tracking
## Methodology, Profiling, and Parallelization Analysis

---

## 1. Topic and Motivation

A bubble flow meter measures gas flow rate by timing a soap-film bubble's travel through a graduated tube — traditionally read manually with a stopwatch. This project automates that measurement using image processing: a camera records the tube, and software detects and tracks the bubble to compute flow rate directly, removing human reaction-time error and enabling repeatable, consistent measurement.

Algorithm 1 is the first of several independent image-processing approaches developed for comparison. It is the **classical computer-vision baseline**: adaptive background subtraction for detection, paired with a nearest-neighbor tracker for maintaining bubble identity across frames.

---

## 2. Methodology

**a. Calibration.** Rather than measuring the tube's physical cross-sectional area, the algorithm uses the tube's own printed volume graduation marks. Two tick marks are selected on a reference frame, and their known volume values supplied, giving a direct linear mapping from pixel row to volume:
`volume_ml = slope × pixel_y + intercept`.
This avoids diameter/area measurement error entirely. (Sanity check: `slope` is always negative here, since pixel-y increases downward while volume increases upward — a positive slope indicates the two tick values were entered in the wrong order.)

**b. Detection.** Each frame is background-subtracted using MOG2 against an adaptively updated statistical background model, isolating changed pixels (the moving bubble) from the static tube, tubing, and background. The foreground mask is cleaned with morphological opening/closing, then contours are extracted and filtered by area to yield candidate bubble blobs per frame.

**c. Tracking.** A nearest-neighbor tracker locks onto one candidate, predicts its next position by constant-velocity (linear) extrapolation, and matches the nearest candidate within a gating distance each frame — ignoring all other simultaneously visible blobs. If no match is found for a set number of frames, the track ends and the next clear detection starts a new track, handling multiple sequential bubbles per video automatically.

**d. Flow rate.** For each completed track, pixel positions are converted to volume via calibration, and a linear regression is fit to volume vs. time; the slope is the flow rate. Tracks are filtered by regression R-squared to discard noisy or fragmented tracks before averaging.

---

## 3. Why This Approach

MOG2 is a standard, low-overhead, real-time-capable detector, and nearest-neighbor tracking is the simplest viable way to maintain bubble identity without requiring a trained model or labeled data. The method also directly parallels the manual process it replaces — a human watching a bubble cross marked points — making it interpretable and easy to validate at every stage.

---

## 4. Advantages and Limitations

**Advantages**
- No training data or labeled dataset required.
- Computationally lightweight; runs on ordinary hardware.
- Handles multiple sequential bubbles per video via automatic track re-acquisition.
- Interpretable at every stage — errors are diagnosable, not hidden in a black box.

**Limitations**
- Struggles with overlapping/clustered bubbles (no appearance model to disambiguate nearby candidates — consistent with the documented occlusion weakness of nearest-neighbor / SORT-family trackers).
- Sensitive to motion blur and low contrast (fast-flow footage produced long detection gaps).
- Small-capacity tubes degrade accuracy (finer real-world-to-pixel scale amplifies detection noise and calibration click precision).
- A consistent ~15-16% overestimation bias was observed against independent reference values across two capacities. Investigation ruled out video frame-rate inaccuracy (verified exact) and calibration tick-pair selection (tube-extremes vs. middle gave near-identical results); the most probable remaining cause is a physical/optical offset (visible meniscus edge vs. true gas boundary), not a computational error. Not conclusively isolated.

---

## 5. Alternative Approaches (context)

- **Frame differencing** — simpler but far more noise-sensitive; MOG2's statistical model is more robust to lighting drift.
- **Optical flow** — captures motion directly rather than via segmented blobs (developed as a separate algorithm in this project).
- **Space-time / kymograph** — collapses tube width to one intensity profile per frame and finds the bubble as a trajectory in an assembled space-time image (developed as a separate algorithm).
- **Kalman-filter tracking** — standard upgrade to the tracker's prediction step; deferred as a future enhancement.
- **Deep-learning detectors** — strong but require labeled data and more compute; deliberately avoided for this baseline.

---

## 6. Dataset Problems Encountered and Resolutions

| Problem | Resolution |
|---|---|
| Tube diameter/area unknown | Switched to graduation-mark pixel-to-volume calibration. |
| Static debris/reflections mistaken for bubble | Confirmed debris is motionless, bubble only visible in motion; background subtraction resolves this by design. |
| Multiple/overlapping bubbles | Nearest-neighbor gating + track re-acquisition (partially effective). |
| Calibration tick-value mislabeling (swapped high/low) | Diagnosed via systematic negative-volume-change pattern; corrected tick order. |
| ROI-crop coordinate mismatch | Fixed by re-adding the ROI pixel offset to reported bubble positions before calibration. |
| Motion blur on fast footage | Lowered background-subtraction sensitivity threshold; improved but did not fully resolve. |
| Small-capacity tube + clustered bubbles | ROI/threshold tuning attempted; remains an open limitation, retained as a deliberate "hard case" for cross-algorithm comparison. |

---

## 7. Profiling Methodology

Profiling uses a custom, algorithm-agnostic harness built on Python's `psutil` (background-thread sampling of CPU%, memory, and thread count during execution) and `cProfile` (function-level time attribution). Its purpose is to make the parallelization discussion evidence-based rather than theoretical.

To ensure trustworthy numbers, timing and function-breakdown are collected in **separate runs**: a "clean" run without cProfile for accurate time/CPU/memory, and a separate cProfile run for the relative function breakdown. In practice, cProfile overhead here proved negligible (within ~3% of the clean run) — because the algorithm's expensive operations are C-implemented OpenCV functions rather than interpreted Python code, so there is little Python-call overhead for cProfile to add. This is itself a useful finding.

All profiling runs were conducted on the same machine (16 physical / 32 logical cores, 2.4 GHz base), in a single clean session with the laptop plugged in, "Best performance" power mode, and background applications closed — after an earlier session showed roughly doubled execution times attributable to thermal throttling / power management, confirming the importance of controlled conditions.

---

## 8. Profiling Results

Measured on two videos of differing length, both in the same clean session:

| Metric | 5000ml fast (7,536 frames) | MVI_3235 (15,675 frames) |
|---|---|---|
| Execution time (multi-threaded) | 11.58 s | 77.06 s |
| Execution time (single-thread forced) | 9.94 s | 90.13 s |
| Speedup (serial / parallel) | **0.86x (parallel slower)** | **1.17x (parallel faster)** |
| Avg / Peak CPU% (multi-threaded) | ~660% / ~1490% | ~714% / ~1450% |
| Peak memory | ~150 MB | ~265 MB |
| Peak thread count | ~109 | ~110 |

**Function-level breakdown (multi-threaded run):** background subtraction (`MOG2.apply`) ~46%, frame reading/decoding (`VideoCapture.read`) ~32%, contour finding ~7%, morphological cleanup ~5%, and all tracking logic combined < 0.2% of runtime.

**Reproducibility:** three independent full runs of MVI_3235 gave consistent flow rate (mean ~10,500 mL/min, within ~2%) and consistent profiling (speedup 1.17-1.19x, efficiency ~16.8%), confirming the results are stable rather than one-off.

### Figures
- `results/plots/serial_vs_parallel_times.png` — serial vs. parallel execution time, per video (the duration-dependence finding).
- `results/plots/cpu_memory_timeseries.png` — CPU% and memory over time; the spiky 400-1450% oscillation visualizes the hybrid serial/parallel nature (bursts of multi-core work interspersed with serial dips); memory flat (no leaks).
- `results/plots/flowrate_distribution.png` — per-track flow rate, clean (R-squared >= 0.9) vs. excluded tracks.
- `results/plots/volume_vs_time_track.png` — a representative track's volume-vs-time fit (R-squared ~ 0.999); slope = flow rate.

---

## 9. Parallelization Analysis

**Algorithm 1 is a hybrid: serial in its outer control flow, but automatically multi-threaded within each frame by OpenCV's internal threading.** We wrote no explicit parallel code, yet CPU utilization of 660-1450% (i.e. ~7 cores active on average, up to ~14 at peak) shows OpenCV's C-level functions (MOG2, morphology, contour finding) parallelize per-frame work across cores on their own.

The **outer flow is inherently serial and cannot be safely parallelized**: MOG2 maintains a running background model updated frame-by-frame (frame N depends on frames 1 through N-1), and the tracker's prediction depends on the previous frame's result. Video decoding is likewise constrained by inter-frame codec dependencies.

**Key finding — parallelization benefit is workload-duration-dependent:**
- On the **short** video (7,536 frames), forced single-thread was *faster* (0.86x speedup — parallel was slower), because the fixed overhead of thread coordination exceeded the benefit over so little work.
- On the **longer** video (15,675 frames), multi-threading genuinely won (1.17x speedup), because the longer runtime amortized that fixed overhead.

This is consistent with **Amdahl's Law**: with a large inherently-serial fraction (~32%+ from decoding plus stateful modeling and sequential tracking), maximum achievable speedup is capped regardless of core count, and practical overhead (thread synchronization, memory-bandwidth contention, hyperthreaded logical cores behaving as less than full physical cores) further limits realized parallel efficiency to ~16.8%.

**Conclusion:** Algorithm 1 offers no meaningful *additional* manual parallelization opportunity — the parallelizable per-frame work is already handled automatically by the library, and the remaining bottlenecks are inherently serial. Per the project brief's guidance that inherently serial computations should remain serial, no forced parallelization was applied. Correctly identifying and quantifying this — including the counterintuitive result that parallelism can be *net-negative* on short workloads — is the deliverable for this algorithm.

---

## 10. Caveats and Limitations of the Measurement

- **Hyperthreading:** the machine has 16 physical / 32 logical cores; CPU% above 100% per core does not map 1:1 to independent compute, so reported core-usage estimates are upper bounds.
- **`cv2.setNumThreads(1)` is partial:** it restricts OpenCV's own threading but not FFmpeg video decoding, which retains its own threads — so the "single-thread" run is not truly single-threaded (observed ~178% CPU even when forced). True fully-serial execution was not achieved; the comparison isolates OpenCV-algorithm-level threading only.
- **MOG2 is stochastic:** track counts vary slightly run-to-run (e.g. 45 vs. 47 tracks), so each run measures a marginally different amount of work; results are reported as ranges/averages across runs.
- **Sampling resolution:** CPU/memory sampled every 0.2 s, so sub-interval spikes may be under-captured; the monitoring thread itself adds a small observer effect.
- **Video decode irregularities:** some source files produced H.264 decode warnings, adding minor per-file decode overhead not representative of clean footage.
- **System conditions matter:** an earlier run under thermal throttling roughly doubled all times; final numbers were taken under controlled conditions. Absolute times are only comparable within a single session.

---

## 11. Summary

Algorithm 1 is a complete, working, classical-computer-vision baseline: functional end-to-end, validated against independent reference values across multiple tube capacities with reasonable (if biased) agreement, and fully profiled with concrete, reproducible resource-usage evidence. Its parallelization behaviour is characterized precisely — a hybrid of automatic library-level per-frame parallelism and an inherently serial outer loop, with a measured, duration-dependent net speedup (0.86x short / 1.17x long) explained by Amdahl's Law and practical overhead. Its open issues (the ~15-16% systematic bias, and reduced reliability on small-scale/clustered-bubble footage) are documented rather than hidden, with the latter retained as a stress-test case for the remaining algorithms.
