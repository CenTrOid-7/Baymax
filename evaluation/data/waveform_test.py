import wfdb
import pandas as pd
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
csvDIR = ROOT / "data" / "raw" / 'ptbxl' / 'ptbxl_database.csv'
DATA_DIR = ROOT / "data" / "raw" / 'ptbxl'

hea_files = sorted(DATA_DIR.rglob("*.hea"))
filepath = hea_files[0].with_suffix("")

record = wfdb.rdrecord(str(filepath))
signals = record.p_signal
print(f"Shape: {signals.shape}")
print(f"No of leads = {len(record.sig_name)}")
print(f"Sampling frequency = {record.fs}")

duration_sec = record.sig_len / record.fs
print(f"Duration: {duration_sec} seconds")

print(f"Missing values: {np.isnan(signals).any()}")
print(f"Inf values = {np.isinf(signals).any()}")
print(f"Minimum amplitude = {np.nanmin(signals)}")
print(f"Maximum aplitude = {np.nanmax(signals)}")

