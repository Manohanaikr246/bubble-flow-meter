"""
visualize_results.py
Generates all key visualizations for Algorithm 1 from already-saved data.
Run this after completing all profiling and flow rate runs.

Produces (saved to results/plots/):
    1. cpu_memory_timeseries.png   -- CPU% and memory over time (clean run)
    2. speedup_comparison.png      -- speedup bar chart (short vs long video)
    3. flowrate_distribution.png   -- per-track flow rate distribution
    4. volume_vs_time_track.png    -- volume-vs-time trajectory for one track

All plots are also saved as high-res PNGs suitable for embedding in report.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
from pathlib import Path
import glob
import sys

# ── output directory ────────────────────────────────────────────────────────
PLOTS_DIR = Path("results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.facecolor": "white",
})


# ── helper ──────────────────────────────────────────────────────────────────
def find_latest_timeseries(summary_df, run_label_pattern):
    """Find the most recent timeseries CSV matching a run_label substring."""
    matches = summary_df[summary_df["run_label"].str.contains(run_label_pattern, na=False)]
    if matches.empty:
        return None
    latest = matches.sort_values("timestamp").iloc[-1]
    path = latest["timeseries_file"]
    if pd.isna(path) or not Path(path).exists():
        return None
    return path


def find_latest_flowrates(stem_pattern):
    """Find most recent flow rates CSV matching a filename stem pattern."""
    matches = list(Path("results/logs").glob(f"*{stem_pattern}*flow_rates.csv"))
    if not matches:
        return None
    return str(sorted(matches)[-1])


def find_latest_tracks(stem_pattern):
    """Find most recent tracks CSV matching a filename stem pattern."""
    matches = list(Path("results/logs").glob(f"*{stem_pattern}*tracks.csv"))
    if not matches:
        return None
    return str(sorted(matches)[-1])


def find_calibration(stem_pattern):
    """Find calibration JSON for a given video stem."""
    matches = list(Path("data/calibration").glob(f"*{stem_pattern}*calibration.json"))
    if not matches:
        return None
    return str(sorted(matches)[-1])


# ── PLOT 1: CPU% and Memory over time (from clean profiling run) ─────────────
def plot_cpu_memory_timeseries(summary_df, video_label="MVI_3235", run_label_pattern="MVI_3235_clean"):
    print(f"[1/4] Plotting CPU% and memory timeseries for {video_label}...")

    ts_path = find_latest_timeseries(summary_df, run_label_pattern)
    if ts_path is None:
        # Try alternate pattern for local sandbox data
        ts_path = find_latest_timeseries(summary_df, "baseline")
        if ts_path is None:
            print("  No matching timeseries found -- skipping.")
            return

    ts = pd.read_csv(ts_path)
    if ts.empty or "t_sec" not in ts.columns:
        print("  Timeseries file is empty or malformed -- skipping.")
        return

    fig, ax1 = plt.subplots(figsize=(10, 4))

    color_cpu = "#2196F3"
    color_mem = "#FF5722"

    ax1.plot(ts["t_sec"], ts["cpu_percent"], color=color_cpu, linewidth=1.2, label="CPU %")
    ax1.axhline(ts["cpu_percent"].mean(), color=color_cpu, linestyle="--",
                linewidth=0.8, alpha=0.7, label=f"Avg CPU: {ts['cpu_percent'].mean():.1f}%")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("CPU Utilization (%)", color=color_cpu)
    ax1.tick_params(axis="y", labelcolor=color_cpu)
    ax1.set_ylim(bottom=0)

    ax2 = ax1.twinx()
    ax2.plot(ts["t_sec"], ts["memory_mb"], color=color_mem, linewidth=1.2,
             linestyle="-.", label="Memory (MB)")
    ax2.set_ylabel("Memory Usage (MB)", color=color_mem)
    ax2.tick_params(axis="y", labelcolor=color_mem)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)

    plt.title(f"Algorithm 1 — CPU% and Memory over Time\n({video_label}, multi-threaded / default run)")
    fig.tight_layout()
    out = PLOTS_DIR / "cpu_memory_timeseries.png"
    plt.savefig(out)
    plt.close()
    print(f"  Saved -> {out}")


# ── PLOT 2: Speedup comparison (short vs long video) ─────────────────────────
def plot_speedup_comparison(summary_df):
    print("[2/4] Plotting serial vs parallel execution time comparison...")

    # Try to read real values from summary CSV first
    data = {}
    for video_label, frames, pattern_clean, pattern_single in [
        ("5000ml fast\n(7,536 frames)", 7536, "5000mlfast_clean", "5000mlfast_singlethread"),
        ("MVI_3235\n(15,675 frames)", 15675, "MVI_3235_clean", "MVI_3235_singlethread"),
    ]:
        clean = summary_df[summary_df["run_label"] == pattern_clean]
        single = summary_df[summary_df["run_label"] == pattern_single]
        if not clean.empty and not single.empty:
            multi_time = clean.sort_values("timestamp").iloc[-1]["total_time_sec"]
            serial_time = single.sort_values("timestamp").iloc[-1]["total_time_sec"]
            data[video_label] = {"single": serial_time, "multi": multi_time, "frames": frames}

    if not data:
        print("  Using hardcoded measured values from profiling runs...")
        data = {
            "5000ml fast\n(7,536 frames)": {"single": 10.722, "multi": 12.522, "frames": 7536},
            "MVI_3235\n(15,675 frames)":   {"single": 93.511, "multi": 78.497, "frames": 15675},
        }

    fig, axes = plt.subplots(1, len(data), figsize=(11, 5), sharey=False)
    if len(data) == 1:
        axes = [axes]
    fig.suptitle("Algorithm 1 — Serial vs. Parallel Execution Time\n"
                 "(forced single-thread vs. OpenCV default multi-thread)",
                 fontsize=13, fontweight="bold")

    colors = {"single": "#F44336", "multi": "#2196F3"}
    bar_labels = {"single": "Single-thread (forced)", "multi": "Multi-thread (default)"}

    for ax, (video_label, times) in zip(axes, data.items()):
        vals = [times["single"], times["multi"]]
        bars = ax.bar([0, 1], vals, width=0.5,
                      color=[colors["single"], colors["multi"]],
                      edgecolor="white", linewidth=1.2)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.02,
                    f"{val:.2f}s", ha="center", va="bottom", fontsize=11, fontweight="bold")

        speedup = times["single"] / times["multi"]
        winner = "Multi-thread faster" if speedup > 1.0 else "Single-thread faster"
        note_color = "#2196F3" if speedup > 1.0 else "#F44336"
        ax.text(0.5, max(vals) * 0.5,
                f"Speedup: {speedup:.2f}x\n({winner})",
                ha="center", va="center", fontsize=10, color=note_color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=note_color, alpha=0.8))

        ax.set_xticks([0, 1])
        ax.set_xticklabels([bar_labels["single"], bar_labels["multi"]], fontsize=9)
        ax.set_ylabel("Execution Time (seconds)")
        ax.set_title(video_label, fontsize=11)
        ax.set_ylim(0, max(vals) * 1.35)
        ax.grid(axis="y", alpha=0.3)

    red_patch = mpatches.Patch(color="#F44336", label="Single-thread (forced via cv2.setNumThreads(1))")
    blue_patch = mpatches.Patch(color="#2196F3", label="Multi-thread (OpenCV default)")
    fig.legend(handles=[red_patch, blue_patch], loc="lower center", ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out = PLOTS_DIR / "speedup_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out}")


# ── PLOT 3: Per-track flow rate distribution ──────────────────────────────────
def plot_flowrate_distribution(video_stem="MVI_3235", r2_threshold=0.9):
    print(f"[3/4] Plotting per-track flow rate distribution for {video_stem}...")

    flow_path = find_latest_flowrates(video_stem)
    if flow_path is None:
        print(f"  No flow rates file found for {video_stem} -- skipping.")
        return

    df = pd.read_csv(flow_path)
    if df.empty:
        print("  Flow rates file is empty -- skipping.")
        return

    clean = df[df["r_squared"] >= r2_threshold]["flow_rate_ml_per_min"]
    noisy = df[df["r_squared"] < r2_threshold]["flow_rate_ml_per_min"]

    fig, ax = plt.subplots(figsize=(9, 4))

    track_ids = df["track_id"].astype(int)
    colors = ["#2196F3" if r >= r2_threshold else "#BDBDBD" for r in df["r_squared"]]

    ax.bar(range(len(df)), df["flow_rate_ml_per_min"], color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(clean.mean(), color="#F44336", linestyle="--", linewidth=1.2,
               label=f"Mean (clean tracks): {clean.mean():.0f} mL/min")
    ax.axhline(clean.median(), color="#FF9800", linestyle=":", linewidth=1.2,
               label=f"Median: {clean.median():.0f} mL/min")

    blue_patch = mpatches.Patch(color="#2196F3", label=f"R² ≥ {r2_threshold} (used in summary, n={len(clean)})")
    grey_patch = mpatches.Patch(color="#BDBDBD", label=f"R² < {r2_threshold} (excluded, n={len(noisy)})")
    handles = [blue_patch, grey_patch] + ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, fontsize=8, loc="upper right")

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(track_ids, fontsize=7, rotation=45)
    ax.set_xlabel("Track ID")
    ax.set_ylabel("Flow Rate (mL/min)")
    ax.set_title(f"Algorithm 1 — Per-Track Flow Rate Distribution\n({video_stem})")

    fig.tight_layout()
    out = PLOTS_DIR / "flowrate_distribution.png"
    plt.savefig(out)
    plt.close()
    print(f"  Saved -> {out}")


# ── PLOT 4: Volume-vs-time trajectory for one representative track ────────────
def plot_volume_vs_time(video_stem="MVI_3235", target_track_id=3):
    print(f"[4/4] Plotting volume-vs-time trajectory for {video_stem}, track {target_track_id}...")

    tracks_path = find_latest_tracks(video_stem)
    cal_path = find_calibration(video_stem)

    if tracks_path is None:
        print(f"  No tracks file found for {video_stem} -- skipping.")
        return
    if cal_path is None:
        print(f"  No calibration file found for {video_stem} -- skipping.")
        return

    tracks = pd.read_csv(tracks_path)
    with open(cal_path) as f:
        cal = json.load(f)

    slope = cal["slope_ml_per_px"]
    intercept = cal["intercept_ml"]

    track_data = tracks[(tracks["track_id"] == target_track_id) & (tracks["detected"] == True)].copy()
    if track_data.empty:
        # Try to find the longest available track
        lengths = tracks[tracks["detected"] == True].groupby("track_id")["frame_idx"].count()
        if lengths.empty:
            print("  No detected frames found -- skipping.")
            return
        target_track_id = lengths.idxmax()
        track_data = tracks[(tracks["track_id"] == target_track_id) & (tracks["detected"] == True)].copy()
        print(f"  Track {target_track_id} not found, using longest track: {target_track_id}")

    track_data["volume_ml"] = slope * track_data["centroid_y"] + intercept
    t = track_data["timestamp_sec"].values
    v = track_data["volume_ml"].values

    # Fit regression line
    m, c = np.polyfit(t, v, 1)
    v_fit = m * t + c

    ss_res = np.sum((v - v_fit) ** 2)
    ss_tot = np.sum((v - v.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    flow_ml_per_min = abs(m) * 60

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(t, v, s=6, color="#2196F3", alpha=0.6, label="Raw centroid positions (detected frames)")
    ax.plot(t, v_fit, color="#F44336", linewidth=2.0,
            label=f"Linear fit: slope = {abs(m):.2f} mL/s\nFlow rate = {flow_ml_per_min:.0f} mL/min  |  R² = {r2:.4f}")

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Volume (mL)")
    ax.set_title(f"Algorithm 1 — Volume vs. Time Trajectory\n(Track {int(target_track_id)}, {video_stem})")
    ax.legend(fontsize=9)

    fig.tight_layout()
    out = PLOTS_DIR / "volume_vs_time_track.png"
    plt.savefig(out)
    plt.close()
    print(f"  Saved -> {out}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    summary_path = Path("results/profiling/summary.csv")
    if not summary_path.exists():
        print("ERROR: results/profiling/summary.csv not found.")
        print("Run the profiling scripts first, then re-run this.")
        sys.exit(1)

    summary_df = pd.read_csv(summary_path)
    print(f"Loaded profiling summary with {len(summary_df)} run entries.\n")

    plot_cpu_memory_timeseries(summary_df, video_label="MVI_3235", run_label_pattern="MVI_3235_clean")
    plot_speedup_comparison(summary_df)
    plot_flowrate_distribution(video_stem="MVI_3235")
    plot_volume_vs_time(video_stem="MVI_3235", target_track_id=3)

    print(f"\nAll plots saved to: {PLOTS_DIR.resolve()}")
    print("These PNG files can be embedded directly into the Algorithm 1 report.")