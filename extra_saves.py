from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
import wfdb
from scipy.signal import butter, sosfiltfilt

# baseline wander 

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
