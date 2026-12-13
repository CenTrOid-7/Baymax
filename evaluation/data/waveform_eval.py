from pathlib import Path
import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__file__).resolve().parents[1]
PTBXL_DIR = ROOT / "data" / "raw" / "ptbxl"
csvDIR = PTBXL_DIR / "ptbxl_database.csv"

df = pd.read_csv(csvDIR)
total_files = len(df)


def compute_statistics(filename_lr, patient_id, ecg_id, idx):
    filepath = PTBXL_DIR / filename_lr

    record = wfdb.rdrecord(str(filepath))
    signals = record.p_signal

    stats = {
        "ECG ID": ecg_id,
        "Patient_ID": patient_id,
        "Shape": signals.shape,
        "Number of leads": len(record.sig_name),
        "Sampling_frequency": record.fs,
        "Duration": record.sig_len / record.fs,
        "Missing_values": int(np.isnan(signals).sum()),
        "Inf values": int(np.isinf(signals).sum()),
        "Min Amp": np.nanmin(signals),
        "Max Amp": np.nanmax(signals),
        "Mean Amp": np.nanmean(signals),
        "Std": np.nanstd(signals),
    }

    print(
        f"[{idx}/{total_files}] Checked ECG {ecg_id} ({filename_lr}) | "
        f"Shape: {stats['Shape']} | NaNs: {stats['Missing_values']}"
    )

    return stats


results = []
for idx, row in enumerate(df.itertuples(index=False), start=1):
    results.append(
        compute_statistics(row.filename_lr, row.patient_id, row.ecg_id, idx)
    )

new_df = pd.DataFrame(results)

new_df.to_csv(r'E:\Abhigyan Bhatt\Baymax\data\derived\waveform_integrity.csv')
print(f"Saved to: Baymax\data\derived\waveform_integrity.csv")