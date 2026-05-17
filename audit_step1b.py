"""Step 1b: label horizon + discharge-censoring audit for label_mortality_7d.

Joins the vaso-eligible label rows back to the source death/admission
files and the aligned transfusion windows, then checks:

  1. dod minus tx_start ≤ 7 days for every positive
  2. for negatives: did the patient leave the hospital alive within 7d?
     If so the label is properly observed. If they were still admitted
     at day 7, the label is censored — but binary 0 here is fine because
     they survived past day 7. If they were discharged with disposition
     unknown, that's the worry case.
  3. how many "negative" rows belong to subjects who *did* die later
     in the same admission (8d–30d) — these are not 7d-positive but
     the model may pick up the same physiology and we want to know how
     many borderline cases there are.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
IMPL = ROOT / "Implementsation final "

ALIGNED_DEATH = ROOT / "aligned" / "aligned_post_death.parquet"
DEATHS_RAW    = ROOT / "New extract" / "deaths_raw.csv"
ADM_FEATURES  = ROOT / "New extract" / "admission_features.csv"


def hr(t): print(f"\n{'='*70}\n{t}\n{'='*70}")


def load_inputs():
    deaths = pd.read_csv(DEATHS_RAW, parse_dates=["death_time"])
    adm    = pd.read_csv(ADM_FEATURES, parse_dates=["admittime", "dischtime"])
    align  = pd.read_parquet(ALIGNED_DEATH)
    align["starttime"] = pd.to_datetime(align["starttime"])
    if "deathtime" in align.columns:
        align["deathtime"] = pd.to_datetime(align["deathtime"], errors="coerce")
    return deaths, adm, align


def main():
    deaths, adm, align = load_inputs()
    print(f"deaths_raw rows={len(deaths):,}  unique subj={deaths.subject_id.nunique():,}")
    print(f"admission_features rows={len(adm):,}")
    print(f"aligned_post_death rows={len(align):,}")
    print(f"  aligned cols: {list(align.columns)}")

    # Pull the vaso-eligible test split and join on transfusion_event_id ↔ episode_id.
    yte = pd.read_csv(IMPL / "y_resp_mortality_vaso_test.csv")
    yte = yte[yte["eligible_vaso"] == True].copy()
    print(f"\nvaso-eligible test rows: {len(yte):,}")
    print(f"  positive rate: {yte.label_mortality_7d.mean():.3%}")

    # The aligned table has transfusion_event_id which should match episode_id.
    align["transfusion_event_id"] = align["transfusion_event_id"].astype(str)
    yte["episode_id"] = yte["episode_id"].astype(str)
    j = yte.merge(align[["transfusion_event_id", "starttime", "deathtime", "hours_to_death"]],
                  left_on="episode_id", right_on="transfusion_event_id", how="left")
    n_match = j["starttime"].notna().sum()
    print(f"  joined to aligned on episode_id: {n_match:,}/{len(j):,} matched")

    # Bring in dischtime as a censoring boundary
    j = j.merge(adm[["hadm_id", "admittime", "dischtime"]], on="hadm_id", how="left")
    j["days_to_death"]    = (j["deathtime"]  - j["starttime"]).dt.total_seconds() / 86400
    j["days_to_disch"]    = (j["dischtime"]  - j["starttime"]).dt.total_seconds() / 86400

    hr("1. Positives — dod within 7d of tx_start?")
    pos = j[j["label_mortality_7d"] == 1]
    has_dt = pos["deathtime"].notna()
    print(f"  positives N={len(pos):,}")
    print(f"  with deathtime present: {has_dt.sum():,}/{len(pos):,}")
    if has_dt.any():
        print(f"  days_to_death  describe: \n{pos.loc[has_dt, 'days_to_death'].describe().to_string()}")
        bad = pos[has_dt & ((pos['days_to_death'] < 0) | (pos['days_to_death'] > 7))]
        print(f"  positives with days_to_death OUTSIDE [0, 7]: {len(bad):,}")
        if len(bad):
            print(bad[["episode_id","starttime","deathtime","days_to_death"]].head(10).to_string(index=False))

    hr("2. Negatives — discharge censoring?")
    neg = j[j["label_mortality_7d"] == 0]
    print(f"  negatives N={len(neg):,}")
    has_disch = neg["days_to_disch"].notna()
    print(f"  with dischtime present: {has_disch.sum():,}/{len(neg):,}")
    print(f"  days_to_disch describe (negatives): \n{neg.loc[has_disch, 'days_to_disch'].describe().to_string()}")
    discharged_alive_within_7d = (neg["days_to_disch"] <= 7) & has_disch & neg["deathtime"].isna()
    discharged_alive_after_7d  = (neg["days_to_disch"] >  7) & has_disch & neg["deathtime"].isna()
    still_admitted_at_7d_no_dt = (neg["days_to_disch"] >  7) & has_disch
    print(f"  negatives discharged ALIVE ≤7d (informatively censored — uncertain status):  {discharged_alive_within_7d.sum():,}")
    print(f"  negatives discharged ALIVE >7d (label observed)                            : {discharged_alive_after_7d.sum():,}")

    # Anyone discharged ≤7d alive who later died — captured via deaths_raw
    deaths_subj = deaths.groupby("subject_id")["death_time"].min().reset_index()
    deaths_subj.columns = ["subject_id", "first_death_time"]
    neg2 = neg.merge(deaths_subj, on="subject_id", how="left")
    neg2["days_to_any_death"] = (neg2["first_death_time"] - neg2["starttime"]).dt.total_seconds() / 86400

    in_7d_via_subject = (neg2["days_to_any_death"] >= 0) & (neg2["days_to_any_death"] <= 7)
    in_8_30d         = (neg2["days_to_any_death"] >  7) & (neg2["days_to_any_death"] <= 30)
    print(f"\n  cross-check via deaths_raw.subject_id (any admission):")
    print(f"    negatives whose subject died ≤7d after tx_start (any adm) : {in_7d_via_subject.sum():,}  ← suspected mislabels")
    print(f"    negatives whose subject died 8–30d after tx_start          : {in_8_30d.sum():,}  ← borderline, not a label bug")

    hr("3. Summary numbers for the writeup")
    n_total = len(j)
    n_pos   = int((j["label_mortality_7d"] == 1).sum())
    n_neg   = n_total - n_pos
    suspect_mislabel = int(in_7d_via_subject.sum())
    informative_censor = int(discharged_alive_within_7d.sum())
    print(f"  vaso-eligible test rows               : {n_total:,}")
    print(f"  positives                              : {n_pos:,}")
    print(f"  negatives                              : {n_neg:,}")
    print(f"  positives with deathtime in window     : {int(((j.label_mortality_7d==1) & j.deathtime.notna() & (j.days_to_death.between(0,7))).sum()):,}")
    print(f"  positives with deathtime MISSING       : {int(((j.label_mortality_7d==1) & j.deathtime.isna()).sum()):,}")
    print(f"  negatives possibly mislabelled (subj died ≤7d): {suspect_mislabel:,} ({suspect_mislabel/max(n_neg,1):.2%})")
    print(f"  negatives discharged alive ≤7d (censored)     : {informative_censor:,} ({informative_censor/max(n_neg,1):.2%})")


if __name__ == "__main__":
    main()
