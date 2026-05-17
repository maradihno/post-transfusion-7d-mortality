"""Step 1 audit: leakage + label horizon + prevalence sanity for the
7-day post-transfusion mortality model on the vaso-eligible cohort.

Run from the project root:
    python3 audit_step1.py

Reports:
  A. Subject-level overlap across train/val/test (vaso-filtered).
  B. Label distribution by split (raw + vaso-eligible).
  C. Suspected proxy-leak features in X_*_v4.parquet.
  D. Hyperparameter assumption check (POS_FRACTION_PER_BATCH vs prevalence).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
IMPL = ROOT / "Implementsation final "

LABEL_COLS = ["label_mortality_7d", "label_vent_7d", "label_rrt_7d", "label_composite_7d"]
ID_COLS    = ["episode_id", "subject_id", "hadm_id", "stay_id"]
ELIG_COLS  = ["eligible_mortality", "eligible_vaso"]


def load_labels():
    out = {}
    for sp in ["train", "val", "test"]:
        df = pd.read_csv(IMPL / f"y_resp_mortality_vaso_{sp}.csv")
        out[sp] = df
    return out


def hr(title: str):
    print(f"\n{'='*70}\n{title}\n{'='*70}")


def section_a_subject_overlap(labels):
    hr("A. Subject-level overlap (train/val/test)")
    for kind, mask_col in [("RAW (no eligibility filter)", None),
                           ("vaso-eligible", "eligible_vaso"),
                           ("mortality-eligible", "eligible_mortality")]:
        subs = {}
        for sp, df in labels.items():
            f = df if mask_col is None else df[df[mask_col] == True]
            subs[sp] = set(f["subject_id"].astype(int))
        tv = subs["train"] & subs["val"]
        tt = subs["train"] & subs["test"]
        vt = subs["val"]   & subs["test"]
        n = {sp: len(s) for sp, s in subs.items()}
        print(f"\n  {kind}")
        print(f"    subjects: train={n['train']:,}  val={n['val']:,}  test={n['test']:,}")
        print(f"    train ∩ val  = {len(tv):,}")
        print(f"    train ∩ test = {len(tt):,}")
        print(f"    val ∩ test   = {len(vt):,}")
        if not (tv or tt or vt):
            print("    OK — splits are subject-disjoint")
        else:
            print("    LEAKAGE — at least one pair shares subjects")
            if tv: print(f"      sample train∩val subj_ids: {list(tv)[:5]}")
            if tt: print(f"      sample train∩test subj_ids: {list(tt)[:5]}")


def section_b_label_dist(labels):
    hr("B. Label distribution per split")
    rows = []
    for sp, df in labels.items():
        for stage_label, sub in [("raw", df), ("vaso-eligible", df[df["eligible_vaso"] == True])]:
            r = {"split": sp, "stage": stage_label, "N": len(sub)}
            for c in LABEL_COLS:
                r[c] = int(sub[c].sum())
                r[c + "_pct"] = sub[c].mean() if len(sub) else np.nan
            rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.float_format", "{:.3f}".format)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))


def section_c_proxy_leak(labels):
    hr("C. Proxy-leak suspicion in X_*_v4 features")
    Xtr_path = IMPL / "X_train_v4.parquet"
    Xtr = pd.read_parquet(Xtr_path)
    print(f"  source: {Xtr_path.name}  shape: {Xtr.shape}")
    y = labels["train"][labels["train"]["eligible_vaso"] == True].copy()
    y["episode_id"] = y["episode_id"].astype(str)
    Xtr["episode_id"] = Xtr["episode_id"].astype(str)
    merged = Xtr.merge(y[["episode_id", "label_mortality_7d"]], on="episode_id", how="inner")
    print(f"  vaso-eligible rows joined: {len(merged):,}  prev={merged['label_mortality_7d'].mean():.3f}")
    target = merged["label_mortality_7d"].astype(float).values

    # Univariate AUROC + Spearman per numeric column. Keep sign so we can
    # see whether high-or-low correlates with death.
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr

    feat_cols = [c for c in merged.columns
                 if c not in ID_COLS + ["label_mortality_7d"]]
    rows = []
    for c in feat_cols:
        v = merged[c]
        if v.dtype == object or v.isna().all():
            continue
        v = v.astype(float).fillna(v.astype(float).median())
        if v.nunique() <= 1:
            continue
        try:
            au = roc_auc_score(target, v)
        except Exception:
            continue
        rho, _ = spearmanr(v, target, nan_policy="omit")
        rows.append({"feature": c, "auroc": au, "abs_au": abs(au-0.5), "spearman": rho})
    df = pd.DataFrame(rows).sort_values("abs_au", ascending=False)
    top = df.head(25)
    print("\n  top-25 most discriminative single features (abs deviation from 0.5):")
    print(top.to_string(index=False))

    # Highlight any feature whose univariate AUROC exceeds 0.80 — that's
    # too predictive to be plausibly causal at the 12-h pre-tx window
    # and warrants a leak inspection.
    suspects = df[df["abs_au"] > 0.30].copy()
    suspects["abs_au"] = suspects["abs_au"].round(3)
    if len(suspects):
        print(f"\n  HIGH-RISK suspects (univariate |AUROC-0.5| > 0.30):  {len(suspects)} features")
        print(suspects.to_string(index=False))
    else:
        print("\n  No single feature exceeds |AUROC-0.5|>0.30 — no obvious univariate leak.")


def section_d_prev_check(labels):
    hr("D. Prevalence vs hyperparameter assumption (POS_FRACTION_PER_BATCH=0.45)")
    for sp, df in labels.items():
        sub = df[df["eligible_vaso"] == True]
        prev = sub["label_mortality_7d"].mean()
        print(f"  {sp:>5}: vaso-eligible N={len(sub):,}  prev={prev:.3%}")
    print("\n  Script comment claims tuning for ~26 % prevalence.")
    print("  If actual vaso-eligible mortality prevalence is far from 26 %,")
    print("  POS_FRACTION_PER_BATCH and FOCAL_ALPHA/GAMMA need re-tuning.")


def main():
    labels = load_labels()
    section_a_subject_overlap(labels)
    section_b_label_dist(labels)
    section_c_proxy_leak(labels)
    section_d_prev_check(labels)


if __name__ == "__main__":
    main()
