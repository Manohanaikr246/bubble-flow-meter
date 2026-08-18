"""
compute_speedup_MVI_3235.py
Reads results/profiling/summary.csv and computes speedup + parallel efficiency
for the most recent MVI_3235 multi-threaded vs single-thread runs.
"""

import sys
sys.path.insert(0, "src")

import pandas as pd
from profiler import compute_speedup

df = pd.read_csv("results/profiling/summary.csv")

default_runs = df[(df["algo_name"] == "algorithm1_blob_tracking") &
                   (df["run_label"] == "MVI_3235_clean")]
parallel_summary = default_runs.iloc[-1].to_dict()

singlethread_runs = df[(df["algo_name"] == "algorithm1_blob_tracking") &
                        (df["run_label"] == "MVI_3235_singlethread")]
serial_summary = singlethread_runs.iloc[-1].to_dict()

compute_speedup(serial_summary, parallel_summary)
