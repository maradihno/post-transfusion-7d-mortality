"""
MVP label-derivation script for post-transfusion respiratory deterioration.

Phase 1: Uses diagnosis-coded Acute Respiratory Failure (ARF) as a proxy
outcome — fast to derive, defensible as a starting point, ~33-50% prevalence.

Phase 2 (later): Replace with the full post-transfusion physiological
deterioration label derived from the SQL extraction outputs.

Usage:
    python derive_resp_labels_mvp.py

Inputs (from your uploads / outputs folder):
    transfusion_level_cohort.csv    — cohort with hadm_id mapping
    diagnoses_raw.csv               — ICD codes
    y_{train,val,test}.csv          — existing ATR labels with episode_id

Outputs:
    y_resp_{train,val,test}.csv     — new label files aligned to existing splits
    resp_label_qc.csv               — QC summary
"""
from pathlib import Path
import pandas as pd
import numpy as np

# Adjust this if your paths differ:
PATH = Path(
    "/Users/asongwemutah/Library/Application Support/Claude/"
    "local-agent-mode-sessions/139f7dfd-15d0-44cd-9431-dc964e70aade/"
    "37086a91-a22d-48fe-8fbb-422d0369271e/local_7dd67477-f681-4fc9-af34-29e7a4a357d1"
)
INPUT_DIR  = PATH / "uploads"
OUTPUT_DIR = PATH / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------- #
# 1. Load cohort and diagnosis tables                                     #
# ----------------------------------------------------------------------- #
print("Loading cohort + diagnoses ...")
cohort = pd.read_csv(
    INPUT_DIR / "transfusion_level_cohort.csv",
    usecols=["transfusion_event_id", "subject_id", "hadm_id"],
    dtype={"transfusion_event_id": str, "subject_id": "Int64", "hadm_id": "Int64"},
).rename(columns={"transfusion_event_id": "episode_id"})

diag = pd.read_csv(
    INPUT_DIR / "diagnoses_raw.csv",
    usecols=["hadm_id", "icd_version", "code", "label"],
    dtype={"hadm_id": "Int64", "icd_version": str, "code": str, "label": str},
)
print(f"  Cohort events: {len(cohort):,}")
print(f"  Diagnosis rows: {len(diag):,}")

# ----------------------------------------------------------------------- #
# 2. Identify admissions with Acute Respiratory Failure                   #
# ----------------------------------------------------------------------- #
# ICD-9 518.5 (post-traumatic pulmonary insufficiency / shock lung)
# ICD-9 518.7 (transfusion-related acute lung injury)
# ICD-9 518.8x (other pulmonary insufficiency including 518.81 acute resp failure)
# ICD-9 518.4  (acute pulmonary edema)
# ICD-10 J96   (respiratory failure)
# ICD-10 J80   (ARDS)
# ICD-10 J81   (pulmonary edema)
arf_mask = (
    ((diag["icd_version"] == "9")
     & (diag["code"].str.startswith(("5185", "5187", "5188", "5184"), na=False)))
  | ((diag["icd_version"] == "10")
     & (diag["code"].str.startswith(("J96", "J80", "J81"), na=False)))
)
arf_hadms = set(diag.loc[arf_mask, "hadm_id"].dropna().astype(int))
print(f"  Admissions with ARF/ARDS/pulm-edema codes: {len(arf_hadms):,}")

# Also a stricter "respiratory failure only" subset (excludes pulmonary edema as more specific)
rf_mask = (
    ((diag["icd_version"] == "9")
     & (diag["code"].str.startswith(("5185", "5187", "5188"), na=False)))
  | ((diag["icd_version"] == "10") & (diag["code"].str.startswith(("J96",), na=False)))
)
rf_hadms = set(diag.loc[rf_mask, "hadm_id"].dropna().astype(int))
print(f"  Admissions with strict respiratory-failure codes only: {len(rf_hadms):,}")

# ----------------------------------------------------------------------- #
# 3. Derive per-episode binary labels                                     #
# ----------------------------------------------------------------------- #
cohort["label_resp_broad"]  = cohort["hadm_id"].isin(arf_hadms).astype(int)
cohort["label_resp_strict"] = cohort["hadm_id"].isin(rf_hadms).astype(int)
print(f"\nEvent-level prevalence:")
print(f"  label_resp_broad  (ARF or ARDS or pulm edema): {cohort['label_resp_broad'].mean():.1%}")
print(f"  label_resp_strict (respiratory failure only):  {cohort['label_resp_strict'].mean():.1%}")

# ----------------------------------------------------------------------- #
# 4. Join to each existing y_*.csv split and save new labels              #
# ----------------------------------------------------------------------- #
qc_rows = []
for split in ["train", "val", "test"]:
    yc = pd.read_csv(INPUT_DIR / f"y_{split}.csv", dtype={"episode_id": str})
    merged = yc.merge(
        cohort[["episode_id", "label_resp_broad", "label_resp_strict"]],
        on="episode_id", how="left",
    )
    # Episodes not in the cohort table get label = 0 (rare; should be 0)
    n_missing = merged["label_resp_broad"].isna().sum()
    merged["label_resp_broad"]  = merged["label_resp_broad"].fillna(0).astype(int)
    merged["label_resp_strict"] = merged["label_resp_strict"].fillna(0).astype(int)

    out_path = OUTPUT_DIR / f"y_resp_{split}.csv"
    keep_cols = ["episode_id", "subject_id", "hadm_id", "stay_id",
                 "label_any_atr", "label_taco", "label_trali",
                 "label_fnhtr", "label_allergic", "label_ahtr",
                 "label_resp_broad", "label_resp_strict"]
    keep_cols = [c for c in keep_cols if c in merged.columns]
    merged[keep_cols].to_csv(out_path, index=False)

    print(f"\n[{split}] N={len(merged):,}  missing-cohort-match={n_missing}")
    print(f"  prev label_resp_broad  = {merged['label_resp_broad'].mean():.1%}")
    print(f"  prev label_resp_strict = {merged['label_resp_strict'].mean():.1%}")
    print(f"  prev label_any_atr (reference) = {merged['label_any_atr'].mean():.2%}")

    qc_rows.append({
        "split": split, "n_events": len(merged),
        "missing_cohort_match": int(n_missing),
        "prev_resp_broad":  float(merged["label_resp_broad"].mean()),
        "prev_resp_strict": float(merged["label_resp_strict"].mean()),
        "prev_any_atr":     float(merged["label_any_atr"].mean()),
        # Subset validation: how many TACO/TRALI positives are also ARF positive?
        "taco_in_resp_broad":
            float(merged.loc[merged["label_taco"] == 1, "label_resp_broad"].mean()
                  if (merged["label_taco"] == 1).any() else float("nan")),
        "trali_in_resp_broad":
            float(merged.loc[merged["label_trali"] == 1, "label_resp_broad"].mean()
                  if (merged["label_trali"] == 1).any() else float("nan")),
    })

# ----------------------------------------------------------------------- #
# 5. QC report                                                             #
# ----------------------------------------------------------------------- #
qc = pd.DataFrame(qc_rows)
qc.to_csv(OUTPUT_DIR / "resp_label_qc.csv", index=False)
print("\n=== QC summary ===")
print(qc.to_string(index=False))
print()

# Validation gates ------------------------------------------------------
print("=== Validation gates ===")
all_pass = True
for _, row in qc.iterrows():
    sp = row["split"]
    # 1) Prevalence in target range
    if not (0.25 < row["prev_resp_broad"] < 0.65):
        print(f"  [{sp}] FAIL: resp_broad prevalence {row['prev_resp_broad']:.1%} outside [25%, 65%]")
        all_pass = False
    else:
        print(f"  [{sp}] PASS: resp_broad prevalence {row['prev_resp_broad']:.1%}")
    # 2) TACO/TRALI subset rate >= 0.7 (relaxed from 0.85 because ICD coding vs. physiological labels)
    for lab in ["taco_in_resp_broad", "trali_in_resp_broad"]:
        if pd.isna(row[lab]):
            continue
        if row[lab] < 0.70:
            print(f"  [{sp}] WARN: only {row[lab]:.1%} of {lab.split('_')[0]} positives have ARF code "
                  f"(physiological label may catch more)")
        else:
            print(f"  [{sp}] PASS: {row[lab]:.1%} of {lab.split('_')[0]} positives are also ARF-coded")
print(f"\nOverall: {'ALL PASS — proceed to training' if all_pass else 'WARNINGS — review before training'}")

print(f"\nFiles written to {OUTPUT_DIR}:")
for split in ["train", "val", "test"]:
    print(f"  y_resp_{split}.csv")
print("  resp_label_qc.csv")
