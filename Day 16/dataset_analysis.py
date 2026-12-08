"""
Day 16 - Quick look at the Traffic Vehicles dataset CSV (per-frame stats).

Reads dataset/csv/vehicle_data_with_speed.csv (one row per video frame),
works out the FPS the CSV was recorded at, prints a summary, and saves
dataset/dataset_overview.png.

Usage:
    python dataset_analysis.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CSV = os.path.join("dataset", "csv", "vehicle_data_with_speed.csv")
OUT = os.path.join("dataset", "dataset_overview.png")
CLASSES = ["Car_Count", "Truck_Count", "Bike_Count", "Bus_Count"]

df = pd.read_csv(CSV)

# Time_To_Cross_sec grows by 1/fps per frame -> recover the source FPS
dt = df["Time_To_Cross_sec"].diff().median()
fps = 1 / dt
print(f"Rows (frames)      : {len(df)}")
print(f"Frame interval     : {dt:.4f} s  ->  {fps:.0f} FPS source")
print(f"Clip duration      : {len(df) / fps:.1f} s")
print(f"Avg speed          : {df['Avg_Speed_kmh'].mean():.1f} km/h "
      f"(min {df['Avg_Speed_kmh'].min():.1f}, max {df['Avg_Speed_kmh'].max():.1f})")
print("Detections by class (summed over frames):")
for c in CLASSES:
    print(f"  {c.replace('_Count', ''):<6}: {int(df[c].sum())}")
print(f"At 60 FPS the same {len(df)} frames would play in {len(df) / 60:.0f} s; "
      f"at 50 FPS in {len(df) / 50:.0f} s.")

t = df["Frame"] / fps
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(t, df["Avg_Speed_kmh"].rolling(int(fps)).mean(), color="#4C78A8")
ax[0].set(title="Average speed (1 s rolling mean)", xlabel="time (s)", ylabel="km/h")
ax[0].grid(alpha=0.3)
ax[1].bar([c.replace("_Count", "") for c in CLASSES], [df[c].sum() for c in CLASSES],
          color="#F58518")
ax[1].set(title="Vehicle detections per class", ylabel="count (all frames)")
plt.tight_layout()
plt.savefig(OUT, dpi=130)
print("Saved", OUT)
