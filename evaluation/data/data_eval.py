2
from pathlib import Path
import ast
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw" / "ptbxl"

DATABASE_PATH = DATA_DIR / "ptbxl_database.csv"
STATEMENTS_PATH = DATA_DIR / "scp_statements.csv"


# --------------------------------------------------
# 1. Load and inspect metadata
# --------------------------------------------------

df = pd.read_csv(DATABASE_PATH)

print("\nDATASET OVERVIEW")
print(f"Total ECG records: {len(df)}")
print(f"Unique ECG IDs: {df['ecg_id'].nunique()}")
print(f"Unique patients: {df['patient_id'].nunique()}")
print(f"Duplicate ECG IDs: {df['ecg_id'].duplicated().sum()}")
print(f"Duplicate filenames: {df['filename_lr'].duplicated().sum()}")

print("\nMissing values:")
print(df.isna().sum())

print("\nRecords per patient:")
print(df.groupby("patient_id").size().describe())

print("\nRecords per predefined fold:")
print(df["strat_fold"].value_counts().sort_index())

patient_fold_counts = df.groupby("patient_id")["strat_fold"].nunique()
patients_in_multiple_folds = patient_fold_counts[patient_fold_counts > 1]

print(
    "\nPatients appearing in multiple folds:",
    len(patients_in_multiple_folds)
)


# --------------------------------------------------
# 2. Check waveform file availability
# --------------------------------------------------

missing = []

unique_filenames = df["filename_lr"].dropna().unique()

for rel_path in unique_filenames:
    normalized_path = str(rel_path).replace("\\", "/").lstrip("/\\")
    base = Path(normalized_path)

    if base.suffix in {".dat", ".hea"}:
        base = base.with_suffix("")

    dat_file = DATA_DIR / base.with_suffix(".dat")
    hea_file = DATA_DIR / base.with_suffix(".hea")

    if not dat_file.exists() or not hea_file.exists():
        missing.append((dat_file, hea_file))

print("\nWAVEFORM FILE CHECK")
print(f"Unique records checked: {len(unique_filenames)}")
print(f"Missing file pairs: {len(missing)}")

for dat_file, hea_file in missing[:20]:
    print(f"Missing: {dat_file} or {hea_file}")

if len(missing) > 20:
    print(f"... and {len(missing) - 20} more.")


# --------------------------------------------------
# 3. Parse SCP codes
# --------------------------------------------------

def parse_scp_codes(value):
    if pd.isna(value):
        return {}

    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


df["scp_codes_parsed"] = df["scp_codes"].apply(parse_scp_codes)

scp_records = []

for _, row in df.iterrows():
    for code, likelihood in row["scp_codes_parsed"].items():
        scp_records.append({
            "ecg_id": row["ecg_id"],
            "scp_code": code,
            "likelihood": likelihood
        })

scp_df = pd.DataFrame(
    scp_records,
    columns=["ecg_id", "scp_code", "likelihood"]
)


# --------------------------------------------------
# 4. SCP code frequency and combinations
# --------------------------------------------------

print("\nSCP CODE ANALYSIS")

print("Total unique SCP codes:", scp_df["scp_code"].nunique())

scp_frequency = scp_df["scp_code"].value_counts()

print("\nSCP code frequencies:")
print(scp_frequency)

print("\nFirst 10 SCP annotations:")
print(scp_df.head(10))

print("\nSCP annotation statistics:")
print(scp_df.describe(include="all"))

codes_per_ecg = scp_df.groupby("ecg_id")["scp_code"].nunique()

print(
    "\nECGs with multiple SCP codes:",
    (codes_per_ecg > 1).sum()
)

codes_per_ecg_list = (
    scp_df.groupby("ecg_id")["scp_code"]
    .agg(list)
)

print("\nMost common SCP code combinations:")
print(codes_per_ecg_list.value_counts().head(20))


# --------------------------------------------------
# 5. Load SCP statement metadata
# --------------------------------------------------

statements_df = pd.read_csv(STATEMENTS_PATH)

if "code" in statements_df.columns:
    statements_df = statements_df.rename(columns={"code": "scp_code"})
elif statements_df.columns[0].startswith("Unnamed"):
    statements_df = statements_df.rename(
        columns={statements_df.columns[0]: "scp_code"}
    )
else:
    statements_df = statements_df.rename(
        columns={statements_df.columns[0]: "scp_code"}
    )

print("\nSCP STATEMENT METADATA")
print("Columns:")
print(statements_df.columns.tolist())

print("\nMissing diagnostic indicators:")
print(statements_df["diagnostic"].isna().sum())

print("\nUnique diagnostic values:")
print(statements_df["diagnostic"].value_counts(dropna=False))

print("\nUnique diagnostic classes:")
print(statements_df["diagnostic_class"].dropna().unique())

print("\nUnique diagnostic subclasses:")
print(statements_df["diagnostic_subclass"].dropna().unique())

print(
    "\nSCP statements marked diagnostic:",
    (pd.to_numeric(statements_df["diagnostic"], errors="coerce") == 1).sum()
)


# --------------------------------------------------
# 6. Merge annotations with SCP metadata
# --------------------------------------------------

statements_df["diagnostic"] = pd.to_numeric(
    statements_df["diagnostic"],
    errors="coerce"
)

merged_df = pd.merge(
    scp_df,
    statements_df,
    on="scp_code",
    how="left"
)

print("\nMERGE CHECK")
print(merged_df.head(10))

print("\nMissing values after merge:")
print(merged_df.isna().sum())

unmatched = merged_df[merged_df["description"].isna()]

print("\nUnmatched SCP codes:")
print(unmatched["scp_code"].unique())


# --------------------------------------------------
# 7. Diagnostic class and subclass analysis
# --------------------------------------------------
diagnostic_df = merged_df[
    (merged_df["diagnostic"] == 1)
].copy()

diagnostic_class_df = diagnostic_df.dropna(
    subset=["diagnostic_class"]
)

diagnostic_subclass_df = diagnostic_df.dropna(
    subset=["diagnostic_subclass"]
)

diagnostic_class_counts = (
    diagnostic_class_df[["ecg_id", "diagnostic_class"]]
    .drop_duplicates()
    .groupby("diagnostic_class")["ecg_id"]
    .nunique()
    .sort_values(ascending=False)
)

diagnostic_subclass_counts = (
    diagnostic_subclass_df[["ecg_id", "diagnostic_subclass"]]
    .drop_duplicates()
    .groupby("diagnostic_subclass")["ecg_id"]
    .nunique()
    .sort_values(ascending=False)
)

print("\nECGs PER DIAGNOSTIC CLASS:")
print(diagnostic_class_counts)

print("\nECGs PER DIAGNOSTIC SUBCLASS:")
print(diagnostic_subclass_counts)


# --------------------------------------------------
# 8. Number of diagnostic classes per ECG
# --------------------------------------------------

diag_classes_per_ecg = (
    diagnostic_class_df.groupby("ecg_id")["diagnostic_class"]
    .nunique()
    .reindex(df["ecg_id"], fill_value=0)
)

print("\nDistinct diagnostic classes per ECG:")
print(diag_classes_per_ecg.value_counts().sort_index())

multi_diag_class_ecgs = diag_classes_per_ecg[
    diag_classes_per_ecg > 1
]

print(
    "\nECGs with more than one diagnostic class:",
    len(multi_diag_class_ecgs)
)

# --------------------------------------------------
# 9. Number of diagnostic subclasses per ECG
# --------------------------------------------------

diag_subclasses_per_ecg = (
    diagnostic_subclass_df.groupby("ecg_id")["diagnostic_subclass"]
    .nunique()
    .reindex(df["ecg_id"], fill_value=0)
)

print("\nDistinct diagnostic subclasses per ECG:")
print(diag_subclasses_per_ecg.value_counts().sort_index())

multi_diag_subclass_ecgs = diag_subclasses_per_ecg[
    diag_subclasses_per_ecg > 1
]

print(
    "\nECGs with more than one diagnostic subclass:",
    len(multi_diag_subclass_ecgs)
)


# --------------------------------------------------
# 10. ECGs without diagnostic annotations
# --------------------------------------------------

missing_diag_ecgs = diag_classes_per_ecg[
    diag_classes_per_ecg == 0
]

print(
    "\nECGs without diagnostic class annotations:",
    len(missing_diag_ecgs)
)


# --------------------------------------------------
# 11. Rhythm and form analysis
# --------------------------------------------------

merged_df["rhythm"] = pd.to_numeric(merged_df["rhythm"], errors="coerce")
merged_df["form"] = pd.to_numeric(merged_df["form"], errors="coerce")

rhythm_df = merged_df[merged_df["rhythm"] == 1].copy()
form_df = merged_df[merged_df["form"] == 1].copy()

rhythm_ecg_counts = (
    rhythm_df[["ecg_id", "scp_code"]]
    .drop_duplicates()
    .groupby("scp_code")["ecg_id"]
    .nunique()
    .sort_values(ascending=False)
)

form_ecg_counts = (
    form_df[["ecg_id", "scp_code"]]
    .drop_duplicates()
    .groupby("scp_code")["ecg_id"]
    .nunique()
    .sort_values(ascending=False)
)

print("\nDISTINCT ECGs PER RHYTHM CODE:")
print(rhythm_ecg_counts)

print("\nDISTINCT ECGs PER FORM CODE:")
print(form_ecg_counts)


# --------------------------------------------------
# 12. SCP likelihood analysis
# --------------------------------------------------

print("\nLIKELIHOOD SUMMARY STATISTICS:")
print(scp_df["likelihood"].describe())

print("\nLIKELIHOOD VALUE COUNTS:")
print(
    scp_df["likelihood"]
    .value_counts(dropna=False)
    .sort_index()
)


# --------------------------------------------------
# 13. Rare SCP codes and diagnostic classes
# --------------------------------------------------

threshold = 10

code_counts = scp_df["scp_code"].value_counts()
rare_codes = code_counts[code_counts <= threshold]
print(f"\nRare SCP codes (annotation count <= {threshold}):")
print(rare_codes)

rare_classes = diagnostic_class_counts[
    diagnostic_class_counts <= threshold
]

print(
    f"\nRare diagnostic classes (ECG count <= {threshold}):"
)
print(rare_classes)

# --------------------------------------------------
# 14. Summary
# --------------------------------------------------

print("\n" + "=" * 50)
print("PTB-XL METADATA EVALUATION SUMMARY")
print("=" * 50)

print(f"Total ECG records: {len(df)}")
print(f"Unique patients: {df['patient_id'].nunique()}")
print(f"Unique SCP codes: {scp_df['scp_code'].nunique()}")
print(f"Diagnostic annotations: {len(diagnostic_df)}")
print(f"Diagnostic classes: {diagnostic_class_counts.size}")
print(f"Diagnostic subclasses: {diagnostic_subclass_counts.size}")
print(f"ECGs without diagnostic class labels: {len(missing_diag_ecgs)}")
print(f"ECGs with multiple diagnostic classes: {len(multi_diag_class_ecgs)}")
print(f"Missing waveform file pairs: {len(missing)}")

print("\nMetadata evaluation completed.")

