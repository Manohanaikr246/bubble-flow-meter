# Bubble Flow Meter

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.x-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.x-150458?logo=pandas&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-3.11-11557C?logo=plotly&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20CPU--only-informational)
![License](https://img.shields.io/badge/license-none%20(all%20rights%20reserved)-lightgrey)

I built this to replace the stopwatch-and-eyeball method of reading a bubble flow meter with something a camera and some image processing can do automatically. A bubble flow meter measures gas flow rate by timing how long a soap-film bubble takes to travel through a graduated tube — normally a person watches it and clicks a stopwatch at two marks. Instead, I record the tube on video and let software detect and track the bubble, converting its position over time directly into a flow rate.

Rather than writing one "final" algorithm, I'm developing and comparing **several independent image-processing approaches** to the same measurement problem, and I'm just as interested in *how each one behaves computationally* (execution time, CPU/memory usage, and whether parallelizing it actually helps) as I am in raw accuracy.

## Status at a glance

| # | Algorithm | Core idea | Status |
|---|---|---|---|
| 1 | Background subtraction (MOG2) + nearest-neighbor tracking | Motion-based blob detection, frame-by-frame tracking | **Complete**, fully profiled, validated against reference values |
| 2 | Space-time image ("kymograph") | Collapse each frame to one column, find the bubble as a diagonal streak across the stacked image | Implemented end-to-end; partially profiled |
| 4 | Robust PCA (RPCA, via Inexact ALM) | Treat a block of frames as one matrix `D = L + S`; the bubble is whatever isn't explained by a low-rank background | Implemented end-to-end; partially profiled |
| 3 | Optical flow (Farneback) | Motion-field estimation | Not started — no code yet |
| — | Gradient / sub-pixel edge detection (accuracy "oracle") | High-precision reference for validating the others | Not started — no code yet |

I'm numbering algorithms by the order I built them, not by any ranking — algorithm 3 is simply missing because I haven't gotten to it yet. I'd rather leave that gap visible than renumber things to look tidier than they are.

## Why three different techniques

- **Algorithm 1 (MOG2 + tracking)** is the classical, interpretable baseline — a statistical background model plus a hand-written nearest-neighbor tracker. It directly mirrors what a person watching the tube actually does.
- **Algorithm 2 (kymograph)** throws away per-frame detection entirely. It compresses the whole video into one space-time image and finds the bubble as a line (via Canny edges + probabilistic Hough transform), which sidesteps frame-by-frame tracking altogether.
- **Algorithm 4 (RPCA)** goes further still: no motion model, no line-finding — it poses detection as a global convex optimization problem (low-rank background vs. sparse foreground) over a batch of frames at once.

Each one also has a genuinely different parallelization story, which is covered in [Profiling & parallelization results](#profiling--parallelization-results) below.

## Architecture

### Per-video pipeline (shared data flow)

Every algorithm needs the same two one-time, interactive setup steps before it can run on a new video: a calibration (pixel → volume mapping) and a region of interest around the tube.

```mermaid
flowchart TD
    V["Raw video\n(data/raw_videos/)"] --> FE["frame_extractor.py\nextract one reference frame"]
    FE --> CAL["calibration.py\nclick 2 known tick marks\n-> pixel-to-volume mapping (JSON)"]
    FE --> ROI["bubble_detector.select_roi()\ndraw a box around the tube\n(shared by all algorithms)"]

    CAL --> A1
    ROI --> A1
    CAL --> A2
    ROI --> A2
    CAL --> A4
    ROI --> A4

    subgraph A1["Algorithm 1 -- MOG2 + tracking"]
        direction TB
        A1a["Per-frame: background subtraction\n+ contour/centroid extraction"] --> A1b["NearestNeighborTracker\n(cross-frame state)"]
    end

    subgraph A2["Algorithm 2 -- Kymograph"]
        direction TB
        A2a["Per-frame: ROI -> row-wise mean\n(embarrassingly parallel)"] --> A2b["Stack into one space-time image\n-> Canny + Hough streak detection\n(whole-image, serial)"]
    end

    subgraph A4["Algorithm 4 -- RPCA"]
        direction TB
        A4a["Split video into frame batches\n(parallel across batches)"] --> A4b["Per batch: solve D = L + S\n(IALM loop, serial within a batch)"] --> A4c["Row-energy peaks -> NearestNeighborTracker\n(reused from Algorithm 1)"]
    end

    A1b --> OUT["flow_calculator.py / compute_flow_rate_from_positions()\nvolume-vs-time linear fit -> flow rate (mL/min)"]
    A2b --> OUT
    A4c --> OUT

    OUT --> CSV["results/logs/*.csv\nresults/algorithm2/logs/*.csv\nresults/algorithm4/logs/*.csv"]
    CSV --> PLOTS["visualize results.py\n-> results/plots/*.png"]
```

### Where cross-frame state actually lives

This matters a lot for the profiling story: each algorithm has a *different* inherently-serial core, and that's what ultimately limits how much parallelizing it can help.

```mermaid
flowchart LR
    subgraph S1["Algorithm 1"]
        direction TB
        s1a["MOG2 background model\n(frame N depends on frames 1..N-1)"]
        s1b["Tracker velocity/position\n(frame N depends on frame N-1)"]
    end
    subgraph S2["Algorithm 2"]
        direction TB
        s2a["Row-mean per frame: NONE\n(fully independent per frame)"]
        s2b["Streak detection: needs the\nFULLY ASSEMBLED image at once"]
    end
    subgraph S4["Algorithm 4"]
        direction TB
        s4a["Across batches: NONE\n(each batch is its own matrix problem)"]
        s4b["Within a batch (ALM loop):\niteration N depends on iteration N-1"]
    end
```

## Profiling & parallelization results

I built a shared profiling harness (`src/profiler.py`) on top of `psutil` (background-thread sampling of CPU%, memory, thread count) and `cProfile` (function-level time attribution), run in separate passes so cProfile's own overhead doesn't contaminate the timing numbers.

**Algorithm 1** is the only one I've profiled exhaustively (28 recorded runs across two videos, multiple repeats for reproducibility):

| Metric | `5000 ml fast` (7,536 frames) | `MVI_3235` (15,675 frames) |
|---|---|---|
| Serial (`cv2.setNumThreads(1)`) | 9.94 s | 90.13 s |
| Multi-threaded (OpenCV default) | 11.58 s | 77.06 s |
| Speedup | **0.86× — parallel is slower** | **1.17× — parallel wins** |
| Avg / peak CPU | ~640% / ~1360% | ~714% / ~1620% |
| Peak memory | ~150 MB | ~265–280 MB |

I did **not** write any parallel code for Algorithm 1 myself — every bit of that multi-core activity is OpenCV's own internal threading inside `MOG2.apply`, `morphologyEx`, etc. The outer per-frame loop (background model + tracker state) is inherently sequential and I left it that way deliberately. The counterintuitive result — threading can make a *short* video slower, purely from thread-coordination overhead that only pays off once there's enough work to amortize it — is, to me, the actually interesting finding here, not just the speedup number.

There's also a consistent **~15–16% systematic overestimation** in Algorithm 1's flow-rate output versus independent reference measurements. I ruled out frame-rate error and calibration-order mistakes; my best guess is a physical/optical offset (the visible meniscus edge vs. the true gas boundary), but I haven't conclusively isolated it.

**Algorithms 2 and 4** have real parallel code paths (`build_kymograph_parallel`, and batch-distributed RPCA respectively) and I've run profiling passes on both, but neither has the repeated-run reproducibility checks or written-up analysis that Algorithm 1 has yet — I'm treating those numbers as preliminary, not final. For Algorithm 4 specifically, a serial vs. parallel comparison on `5000 ml fast` (~18 s serial vs. ~13–14 s parallel across repeated runs) does show a genuine, repeatable win from batch-level parallelism, which is the opposite parallelization structure from Algorithm 1 (there, the parallel part is automatic and library-internal; here, the parallel part is the batching I wrote, and the serial part is the inherently-sequential ALM solver *within* a batch).

### Figures (generated directly by the algorithms, not mockups)

| | |
|---|---|
| ![Serial vs parallel execution time](docs/screenshots/algo1_speedup_serial_vs_parallel.png) **Algorithm 1 — serial vs. parallel execution time.** The duration-dependent speedup described above, for both profiled videos. | ![CPU and memory over time](docs/screenshots/algo1_cpu_memory_timeseries.png) **Algorithm 1 — CPU% and memory over time** (`MVI_3235`, multi-threaded run). The oscillation between ~400% and ~1450% CPU visualizes the hybrid serial/parallel nature of the per-frame loop; memory stays flat (no leaks). |
| ![Per-track flow rate distribution](docs/screenshots/algo1_flowrate_distribution.png) **Algorithm 1 — per-track flow rate distribution** (`MVI_3235`). Tracks below the R²≥0.9 quality threshold (grey) are excluded from the summary statistics. | ![Volume vs time fit](docs/screenshots/algo1_volume_vs_time_fit.png) **Algorithm 1 — volume-vs-time fit for one track.** The fit slope *is* the flow rate; R²≈0.999 here is a clean, high-confidence track. |

![Kymograph space-time image](docs/screenshots/algo2_kymograph_spacetime_image.png)
**Algorithm 2 — the actual kymograph (space-time image)** generated for `5000 ml fast.mp4`. Each column is one video frame collapsed to a row-wise intensity mean; a bubble passing through the tube shows up as a diagonal streak, which is what the Hough transform detects.

## Project structure

```
bubble-flow-meter/
├── README.md                        # this file
├── docs/
│   └── screenshots/                 # figures embedded above, generated by the pipeline itself
└── bubble_flow_meter/
    ├── data/
    │   ├── raw_videos/{camera,phone}/   # source videos (gitignored -- not in this repo, ~9.5 GB locally)
    │   ├── calibration/                 # per-video reference frames + calibration JSON
    │   └── extracted_frames/            # debug frame dumps (gitignored, ~17 GB locally)
    ├── src/
    │   ├── frame_extractor.py           # pull a reference frame / metadata from a video
    │   ├── calibration.py               # click 2 tick marks -> pixel-to-volume mapping
    │   ├── bubble_detector.py           # Algorithm 1: MOG2 detection + NearestNeighborTracker
    │   │                                 #   (select_roi() and the tracker class are shared by Algorithms 1 & 4)
    │   ├── flow_calculator.py           # Algorithm 1: tracks -> per-track flow rate + summary
    │   ├── algorithm2_kymograph/
    │   │   └── algorithm2_kymograph.py  # Algorithm 2: space-time image + streak detection
    │   ├── algorithm4_rpca/
    │   │   └── algorithm4_rpca.py       # Algorithm 4: batched Robust PCA (IALM solver)
    │   ├── profiler.py                  # shared profiling harness (time/CPU/memory/threads + cProfile)
    │   ├── run_algo2.py, run_algo4.py   # interactive per-video runners (edit a few lines, then run)
    │   ├── run_algo2_profiling.py, run_algo4_profiling.py
    │   ├── run_profiling_*.py           # Algorithm 1 profiling drivers (per video, serial/parallel)
    │   ├── compute_speedup_*.py         # serial-vs-parallel speedup + efficiency calculations
    │   ├── visualize results.py         # generates the figures under results/plots/
    │   └── utils.py                     # currently empty — reserved, unused
    ├── results/
    │   ├── logs/                        # Algorithm 1 per-video tracks + flow-rate CSVs
    │   ├── algorithm2/{logs,plots}/     # Algorithm 2 streak CSVs + kymograph image
    │   ├── algorithm4/logs/             # Algorithm 4 position + flow-rate CSVs
    │   ├── profiling/                   # profiling summary.csv + time-series + cProfile dumps
    │   └── plots/                       # Algorithm 1 result figures
    └── report/
        ├── README.md                    # earlier, algorithm-1-focused project README
        ├── Algorithm_1_Report.md        # full methodology/profiling write-up for Algorithm 1
        ├── Track_Architecture_1.2.md    # detailed architecture/data-flow audit of the whole repo
        └── requirements.txt
```

> Note: an earlier revision of `report/README.md` described `requirements.txt` and a project `README.md` as living at the `bubble_flow_meter/` root — they're actually nested under `report/`, as shown above. This top-level README is now the canonical one for the whole repo.

## Setup

```bash
git clone https://github.com/Manohanaikr246/bubble-flow-meter
cd bubble-flow-meter/bubble_flow_meter

python -m venv .venv
# Windows PowerShell:
& ".venv\Scripts\Activate.ps1"
# macOS/Linux:
source .venv/bin/activate

pip install -r report/requirements.txt
```

**No environment variables, API keys, or external services are needed.** Everything here runs locally against video files on disk — there's no `.env` to configure and nothing to rotate.

Dependencies (`report/requirements.txt`): `opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`, `psutil`, `tqdm`, and `filterpy` (installed for a planned Kalman-filter tracker upgrade — not used by any code path yet).

The interactive scripts (`calibration.py`, `select_roi()`, which `run_algo2.py`/`run_algo4.py` also call) open `cv2` GUI windows, so they need a display — they are not currently headless-safe.

## Usage

### Algorithm 1 (background subtraction + tracking)

```bash
python src/frame_extractor.py       # 1. extract a reference frame (edit the video path in __main__ first)
python src/calibration.py           # 2. click 2 known tick marks -> calibration JSON
python src/bubble_detector.py       # 3. draw an ROI around the tube -> per-frame tracking CSV
python src/flow_calculator.py       # 4. tracks + calibration -> per-track flow rate CSV
```

### Algorithm 2 (kymograph)

Edit the four `CHANGE`-marked lines at the top of `run_algo2.py` (video filename/path, reference frame, and a rough `expected_flow_ml_per_min` guess — used only to pick a plausible slope search band, so being off by ~2× is fine), then:

```bash
python src/run_algo2.py
```

### Algorithm 4 (RPCA)

Edit the `CHANGE`-marked lines at the top of `run_algo4.py`, then:

```bash
python src/run_algo4.py
```

`batch_size` controls memory directly — RPCA needs the whole batch resident at once (`D`, `L`, `S`, `Y` simultaneously), so a full-length, full-resolution matrix would need tens of GB of RAM. The defaults (`batch_size=300`, `downsample_factor=2`) keep each batch to roughly half a GB.

### Profiling (Algorithm 1)

```bash
python src/run_profiling_5000mlfast.py              # multi-threaded (OpenCV default)
python src/run_profiling_5000mlfast_singlethread.py # forced single-thread
python src/compute_speedup_5000mlfast.py            # speedup + efficiency
python "src/visualize results.py"                   # generate the figures shown above
```

Equivalent `_MVI_3235` scripts exist for the second profiled video. I ran these under controlled conditions (laptop plugged in, "Best performance" power mode, background apps closed) — an earlier uncontrolled session showed roughly double the execution times from thermal throttling, so absolute numbers are only comparable within one session.

## Known limitations / what's still missing

I'd rather be upfront about the rough edges than let the README imply this is more finished than it is:

- **Algorithms 3 (optical flow) and the accuracy "oracle" (sub-pixel edge detection) don't exist yet** — no code has been written for either.
- **Algorithm 1's ~15–16% overestimation bias** against independent reference values is documented but not root-caused.
- **Algorithm 1 struggles with overlapping/clustered bubbles** and small-capacity tubes (finer real-world-to-pixel scale amplifies both detection noise and my calibration-click precision) — retained deliberately as a stress case rather than hidden.
- **Algorithms 2 and 4 are missing the reproducibility checks** (repeated runs, variance across runs) that Algorithm 1 has. Their profiling numbers exist but are preliminary.
- **Algorithm 2 needs a rough a-priori flow-rate guess** (`expected_flow_ml_per_min`) to set its noise-rejection slope band; a wrong guess for a new tube capacity can silently reject every real streak.
- **No batch/headless entry point.** Calibration and ROI selection are both interactive (`cv2` mouse callbacks / `cv2.selectROI`), so a brand-new, never-calibrated video can't currently be processed without a display.
- **The "serial" baseline isn't fully serial.** `cv2.setNumThreads(1)` restricts OpenCV's own thread pool but not FFmpeg's video-decode threads, so even the "single-thread" profiling runs show dozens of threads — the serial/parallel comparison isolates OpenCV-algorithm-level threading specifically, not true single-threaded execution.
- **Everything is CPU-only, measured on one machine** (16 physical / 32 logical cores). The specific speedup/efficiency numbers above are not claimed to generalize to other hardware.
- `src/utils.py` is currently an empty placeholder, and `run_pipeline.py`'s documented no-code-change batch workflow depends on a `data/manifest.csv` that doesn't exist in this repo yet, so that particular entry point isn't runnable as documented.

### Roadmap

- Implement Algorithm 3 (Farneback optical flow) and the gradient/sub-pixel-edge accuracy oracle, so all five originally planned approaches exist and can be compared on the same videos.
- Bring Algorithms 2 and 4 up to the same profiling rigor as Algorithm 1 (repeated runs, documented variance, written analysis).
- Investigate the Algorithm 1 bias more directly — most likely via a controlled test rig where the true gas boundary is independently known.
- Add a real Kalman filter to replace the linear-extrapolation tracker (the code is already structured so this only touches `predict_next_position()` and the match-gating logic).
- A headless calibration/ROI path, so new videos don't strictly require a display.

## License

There is no license file in this repository. That means standard copyright applies by default — I haven't granted any reuse, modification, or redistribution rights beyond what you can see. If you want to use this code, ask me first.
