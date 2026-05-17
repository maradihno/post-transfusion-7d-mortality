"""Step 1c: label horizon + censoring audit using the FULL transfusion cohort.

Replaces audit_step1b.py — that one only joined on aligned_post_death which is a 6.9k subset. The master tx_start source is transfusion_level_cohort.csv (one row per transfusion_event_id == episode_id).
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent
IMPL = ROOT / "Implementsation final "

COHORT_CSV = IMPL / "transfusion_level_cohort.csv"
DEATHS_CSV = ROOT / "New extract" / "deaths_raw.csv"
ADM_CSV    = ROOT / "New extract" / "admission_features.csv"


def hr(t): print(f"\n{'='*70}\n{t}\n{'='*70}")


def main():
    cohort = pd.read_csv(COHORT_CSV, parse_dates=["starttime", "endtime"], low_memory=False)
    cohort = cohort[["transfusion_event_id", "subject_id", "hadm_id", "starttime", "endtime"]].copy()
    cohort["transfusion_event_id"] = cohort["transfusion_event_id"].astype(str)
    print(f"cohort rows: {len(cohort):,}  unique tx_event_ids: {cohort['transfusion_event_id'].nunique():,}")

    deaths = pd.read_csv(DEATHS_CSV, parse_dates=["death_time"])
    deaths_subj = deaths.groupby("subject_id")["death_time"].min().reset_index()
    deaths_subj.columns = ["subject_id", "first_death_time"]

    adm = pd.read_csv(ADM_CSV, parse_dates=["admittime", "dischtime"])
    adm = adm[["hadm_id", "admittime", "dischtime"]].copy()

    for sp in ["train", "val", "test"]:
        hr(f"SPLIT: {sp}")
        y = pd.read_csv(IMPL / f"y_resp_mortality_vaso_{sp}.csv")
        y = y[y["eligible_vaso"] == True].copy()
        y["episode_id"] = y["episode_id"].astype(str)
        n0 = len(y); print(f"  vaso-eligible rows: {n0:,}  prev={y.label_mortality_7d.mean():.3%}")

        j = y.merge(cohort, left_on="episode_id", right_on="transfusion_event_id", how="left", suffixes=("", "_cohort"))
        n_match = j["starttime"].notna().sum()
        print(f"  joined on episode_id ↔ transfusion_event_id: {n_match:,}/{n0:,}")

        if n_match < n0:
            print(f"  WARN: {n0 - n_match:,} rows did not match cohort.")

        # Bring death timestamps in (per subject, earliest)
        j = j.merge(deaths_subj, on="subject_id", how="left")
        # Bring discharge in (per hadm_id)
        j = j.merge(adm, left_on="hadm_id", right_on="hadm_id", how="left")

        j["days_to_death"] = (j["first_death_time"] - j["starttime"]).dt.total_seconds() / 86400
        j["days_to_disch"] = (j["dischtime"]        - j["starttime"]).dt.total_seconds() / 86400

        pos = j[j["label_mortality_7d"] == 1]
        neg = j[j["label_mortality_7d"] == 0]

        # 1) Positives: do they have a death and is it in [0,7d]?
        has_death = pos["first_death_time"].notna()
        in_window = has_death & pos["days_to_death"].between(0, 7)
        outside   = has_death & ~pos["days_to_death"].between(0, 7)
        no_death  = ~has_death
        print(f"\n  POSITIVES n={len(pos):,}")
        print(f"    death recorded ≤7d (correctly labelled positive)        : {in_window.sum():,}  ({in_window.mean():.2%})")
        print(f"    death recorded but OUTSIDE [0,7d] (potential mis-label) : {outside.sum():,}  ({outside.mean():.2%})")
        print(f"    no death record at all but labelled positive             : {no_death.sum():,}  ({no_death.mean():.2%})")
        if outside.any():
            print(f"    days_to_death distribution for OUTSIDE-window positives:")
            print(pos.loc[outside, "days_to_death"].describe().to_string())

        # 2) Negatives: any of them subjects who actually died ≤7d?
        had = neg["first_death_time"].notna()
        died_in_7d = had & neg["days_to_death"].between(0, 7)
        died_8_30  = had & neg["days_to_death"].between(7.0001, 30)
        print(f"\n  NEGATIVES n={len(neg):,}")
        print(f"    subject died ≤7d after tx_start (suspected mis-label) : {died_in_7d.sum():,}  ({died_in_7d.mean():.2%})")
        print(f"    subject died 8–30d after tx_start (borderline)         : {died_8_30.sum():,}  ({died_8_30.mean():.2%})")

        # 3) Censoring: discharged alive ≤7d means the patient *might* have
        # died at home and we never saw it. With deaths_raw we can
        # cross-check this for a fraction of cases.
        dis_within_7d = (neg["days_to_disch"].between(0, 7)) & neg["first_death_time"].isna()
        dis_after_7d  = (neg["days_to_disch"] > 7) & neg["first_death_time"].isna()
        no_disch      = neg["dischtime"].isna()
        print(f"\n  NEGATIVE censoring picture (deaths_raw flags subjects with ANY recorded dod):")
        print(f"    discharged alive ≤7d, no dod recorded (POTENTIAL censoring) : {dis_within_7d.sum():,}  ({dis_within_7d.mean():.2%})")
        print(f"    discharged after 7d, no dod recorded (label observed)        : {dis_after_7d.sum():,}  ({dis_after_7d.mean():.2%})")
        print(f"    no dischtime (still admitted in extract / unknown)            : {no_disch.sum():,}  ({no_disch.mean():.2%})")


if __name__ == "__main__":
    main()
