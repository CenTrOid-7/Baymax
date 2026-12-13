from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
import wfdb
from scipy.signal import butter, sosfiltfilt
ROOT = Path(__file__).resolve().parents[2]
csvDIR = ROOT / "data" / "raw" / "ptbxl" / "ptbxl_database.csv"
DATA_DIR = ROOT / "data" / "raw" / "ptbxl"

hea_files = sorted(DATA_DIR.rglob("*.hea"))
filepath = hea_files[0].with_suffix("")

record = wfdb.rdrecord(str(filepath))
signals = record.p_signal

fs = record.fs
n_samples = record.sig_len
t = np.arange(n_samples) / fs

fig, axes = plt.subplots(4, 3, figsize=(15, 10), sharex=True, sharey=True)
axes_flat = axes.flatten()

for i in range(min(record.n_sig, 12)):
    ax = axes_flat[i]
    ax.plot(t, signals[:, i], color="black", linewidth=0.8)
    ax.set_title(record.sig_name[i], fontweight="bold", loc="left", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

for ax in axes[-1, :]:
    ax.set_xlabel("Time (s)")

for ax in axes[:, 0]:
    ax.set_ylabel(f"Amplitude ({record.units[0]})")

fig.suptitle("12-Lead ECG (4x3 Layout)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

lead = signals[:, 0]

mean = np.nanmean(lead)
std = np.nanstd(lead)
print(
    f"Lead {record.sig_name[0]} -> Mean: {mean:.4f} {record.units[0]}, Std Dev:"
    f" {std:.4f} {record.units[0]}"
)

time = np.arange(len(lead)) / fs

plt.figure(figsize=(12, 4))
plt.plot(time, lead, linewidth=1)
plt.title(f"Lead {record.sig_name[0]} ECG Signal (10s)")
plt.xlabel("Time (seconds)")
plt.ylabel(f"Amplitude ({record.units[0]})")
plt.xlim(0, 10)
plt.grid(True, alpha=0.3)
plt.show()

lead_clean = np.nan_to_num(
    lead, nan=mean
)  
n = len(lead_clean)
yf = rfft(lead_clean - mean)  
xf = rfftfreq(n, d=1 / fs)
magnitude = np.abs(yf) * (2.0 / n)

plt.figure(figsize=(10, 4))
plt.plot(xf, magnitude, linewidth=1)
plt.title(f"Lead {record.sig_name[0]} Frequency Spectrum (0 – 5 Hz)")
plt.xlabel("Frequency (Hz)")
plt.ylabel(f"Amplitude ({record.units[0]})")
plt.xlim(0, 5)
plt.grid(True, alpha=0.3)
plt.show()

lowcut = 0.5
highcut = 40.0
order = 4
sos = butter(
    order,
    0.5,
    btype="lowpass",
    fs=fs,
    output="sos"
)

estimated_baseline = sosfiltfilt(sos, lead_clean)

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(time, lead, label="Raw ECG", color="tab:blue", alpha=0.75)
ax.plot(time, estimated_baseline, label="Baseline Wander (< 0.5 Hz)", color="tab:red", linewidth=2)

ax.set_title(f"Raw ECG vs. Baseline Wander ({record.sig_name[0]})")
ax.set_xlabel("Time (s)")
ax.set_ylabel(f"Amplitude ({record.units[0]})")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

b_mean = np.nanmean(estimated_baseline)
b_std  = np.nanstd(estimated_baseline)
b_min = np.nanmin(estimated_baseline)
b_max = np.nanmax(estimated_baseline)

b_range = b_max - b_min

corrected_lead = lead - estimated_baseline

f, x = plt.subplots(figsize = (12, 4))
x.plot(time, lead, label = 'Original lead', color = 'blue', alpha = 0.8)
x.plot(time, corrected_lead, label = 'Corrected', color ='red', alpha = 0.8)
x.set_xlabel("Time (s)")
x.set_ylabel("Amplitude")

x.legend()
x.grid(True, alpha =0.3)

plt.tight_layout()
plt.show()

