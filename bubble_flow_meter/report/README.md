# Bubble Flow Meter — Image Processing Flow Rate Measurement

Automated measurement of gas flow rate from video of a bubble flow meter, replacing the traditional manual stopwatch method. A soap-film bubble rises through a graduated tube; the software detects and tracks it across video frames and computes flow rate from how fast its position (and therefore volume) changes over time.

This project develops and compares **multiple independent image-processing algorithms** for this task, with a focus on **computational profiling and parallelization behaviour** (execution time, CPU/memory/thread utilization, speedup, and parallel efficiency) rather than solely on measurement accuracy.

## Algorithms

| # | Algorithm | Core principle | Status |
|---|---|---|---|
| 1 | Background subtraction (MOG2) + nearest-neighbor tracking | Motion-based detection + heuristic tracking | Complete (incl. profiling) |
| 2 | Space-time image (kymograph) | Space-time projection + line/slope detection | Planned |
| 3 | Optical flow (Farneback) | Motion-field estimation | Planned |
| 4 | FFT / frequency-domain | Frequency analysis of periodic bubble passage | Planned |
| (oracle) | Gradient + sub-pixel edge detection | High-precision accuracy reference | Planned |

## Project structure

```
bubble_flow_meter/
├── data/
│   ├── raw_videos/{camera,phone}/   # source videos
│   ├── calibration/                 # per-video reference frames + calibration JSON
│   └── extracted_frames/            # debugging frame dumps (optional)
├── src/
│   ├── frame_extractor.py           # pull frames / metadata from a video
│   ├── calibration.py               # click 2 tick marks -> pixel-to-volume mapping
│   ├── bubble_detector.py           # Algorithm 1: detection + tracking
│   ├── flow_calculator.py           # tracks -> per-track flow rate + summary
│   ├── profiler.py                  # generic profiling harness (time/CPU/memory/threads)
│   ├── visualize_results.py         # generate result plots
│   └── run_profiling_*.py           # per-video profiling driver scripts
├── results/
│   ├── logs/                        # per-video tracks + flow rate CSVs
│   ├── profiling/                   # profiling summary + time-series + cProfile output
│   └── plots/                       # generated figures
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
& ".venv\Scripts\Activate.ps1"
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Basic workflow (Algorithm 1, per video)

1. **Extract a reference frame** (edit the target video path in the script's `__main__` block):
   ```bash
   python src/frame_extractor.py
   ```
2. **Calibrate** — click two tick marks of known volume; produces a pixel-to-volume mapping:
   ```bash
   python src/calibration.py
   ```
   (Sanity check: the printed `slope_ml_per_px` should be negative, since pixel-y increases downward while volume increases upward.)
3. **Detect + track** — draw an ROI around the tube; produces a per-frame tracking CSV:
   ```bash
   python src/bubble_detector.py
   ```
4. **Compute flow rate** — converts tracked positions to volume and fits flow rate per bubble:
   ```bash
   python src/flow_calculator.py
   ```

## Profiling workflow (Algorithm 1)

Run under clean conditions (laptop plugged in, "Best performance" power mode, background apps closed):

```bash
python src/run_profiling_5000mlfast.py              # default multi-threaded
python src/run_profiling_5000mlfast_singlethread.py # forced single-thread
python src/compute_speedup_5000mlfast.py            # speedup + efficiency
python src/visualize_results.py                     # generate figures
```

## Notes

- Calibration uses the tube's own printed volume graduations (pixel-to-volume mapping) — no physical tube-diameter measurement is required.
- The pipeline is designed so detection output is a structured per-frame time series, allowing a Kalman filter to be added to the tracker later without restructuring.
- Measurement accuracy is validated against manual/independent reference values where available; a consistent systematic bias was observed and is documented in the Algorithm 1 report.
