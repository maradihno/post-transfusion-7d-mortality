# Post-Transfusion 7-Day Mortality on MIMIC-IV

A multimodal deep-learning model that predicts 7-day all-cause mortality after
a blood-product transfusion in critically-ill ICU patients, using structured
clinical data and free-text notes from MIMIC-IV. Built as the M.S. capstone
project at Montclair State University (graduated May 2026).

> **Why this project?** Transfusion-associated decompensation in the sickest
> ICU patients (those on vasopressors at the time of transfusion) is
> under-modelled in the literature, despite this sub-cohort accounting for a
> disproportionate share of inpatient mortality. The aim is to quantify how
> much a modern multimodal model (tabular + irregularly-sampled time series +
> ClinicalBERT note embeddings) adds over a strong tabular tree baseline at
> matched prevalence.

---

## Headline results

| Cohort | Primary endpoint | N (test) | Prevalence | Test AUROC | Test AUPRC |
|---|---|---:|---:|---:|---:|
| Broad respiratory deterioration (Phase 1) | `label_resp_broad` | 25 k | 36 % | **0.792** | **0.809** |
| Tier-2 respiratory deterioration (Phase 1) | `label_resp_strict` | 25 k | 32 % | **0.767** | **0.736** |
| Vasopressor-eligible (Phase 4)             | `label_mortality_7d` | 2 282 | 23 % | **~0.70** | **~0.30** |

Numbers come from [`FIrst run/resp_metrics.json`](FIrst%20run/resp_metrics.json)
(Phase 1) and the Phase 4 vaso-cohort run printed at the end of
[`resp_mortality_deep_model.py`](resp_mortality_deep_model.py). The Phase 4
number is on a much smaller, much sicker sub-cohort — the dramatic AUROC drop
reflects narrower physiological variance and a higher ceiling on irreducible
noise (see *Limitations*).

---

## What the model does

```
                ┌──────────────────────────┐
  Lab/vital     │  Tabular MLP encoder      │
  aggregates ──▶│  (~290 features, 12-h     │── 64-d ─┐
                │   pre-tx window)          │         │
                └──────────────────────────┘         │
                ┌──────────────────────────┐         │
  Time series   │  BiGRU + attention pool   │── 128-d ┤
  (irregular) ─▶│  (multi-channel temporal  │         │── fusion ── 64-d ── linear head ── 4 logits
                │   tensor with mask)       │         │              ▲
                └──────────────────────────┘         │              │
                ┌──────────────────────────┐         │     focal + aux losses,
  RR-snippet    │  Frozen ClinicalBERT      │── 64-d ─┘     5-seed ensemble,
  clinical    ─▶│  → 2-layer projector      │              SWA last 4 epochs,
  notes         │  (max-pool, presence-     │              isotonic calibration
                │   gated)                  │
                └──────────────────────────┘
```

- **Targets (Phase 4):** `label_mortality_7d` (primary), with `label_vent_7d`,
  `label_rrt_7d`, `label_composite_7d` as auxiliary heads (loss weight 0.3).
- **Training tricks:** focal loss (α = 0.5, γ = 0.5), mixup α = 0.2,
  weighted positive sampler at 45 % per batch, 5-seed ensemble
  (11/23/47/89/173), SWA on the last 4 epochs, isotonic calibration on the
  validation fold.
- **Baselines:** LightGBM on `tab+temp`, LightGBM on `tab+temp+notes`,
  logistic stacker over LightGBM + deep model, ICU-only sub-cohort eval,
  top-decile precision/recall, 1 000-replicate bootstrap confidence
  intervals.

---

## Repo layout

```
.
├── resp_mortality_deep_model.py        # Phase 4 — vaso-cohort 7d mortality (primary deliverable)
├── resp_mortality_deep_model.ipynb     # Colab original
├── audit_step1.py                      # Step-1 audit: splits, prevalence, univariate leak check
├── audit_step1b.py                     # Step-1 audit: label horizon vs aligned_post_death
├── audit_step1c.py                     # Step-1 audit: full-cohort label horizon + censoring
├── FIrst run/                          # Phase 1 — broad respiratory-deterioration label
│   ├── resp_deterioration_deep_model.py
│   ├── resp_deterioration_deep_model.ipynb
│   ├── derive_resp_labels_mvp.py
│   ├── resp_metrics.json               # headline metrics
│   └── pr_curve_resp*.png              # PR curves on the test set
├── requirements.txt
├── LICENSE                             # MIT (code only)
└── README.md
```

Data files (`X_*.parquet`, `y_*.csv`, `temporal_*.npz`,
`notes_clinicalbert_rr_*.npy`, `*.pt` weights, prediction CSVs) are **not**
committed. See *Data access* below.

---

## Data access

This project uses **MIMIC-IV v2.2** from PhysioNet. The data is governed by
the PhysioNet Credentialed Health Data Use Agreement and **cannot be
redistributed**. To run the code end-to-end you must:

1. Complete CITI "Data or Specimens Only Research" training.
2. Sign the PhysioNet DUA and become a credentialed user.
3. Download MIMIC-IV from <https://physionet.org/content/mimiciv/>.
4. Extract the cohort tables this project expects:
   - `transfusion_level_cohort.csv` — one row per transfusion event, with
     `transfusion_event_id` (= `episode_id`), `subject_id`, `hadm_id`,
     `stay_id`, `starttime`, `endtime`, product family.
   - `y_resp_mortality_vaso_{train,val,test}.csv` — labels + `eligible_vaso`
     flag.
   - `X_{train,val,test}_v4.parquet` — 290-column tabular feature matrix
     (12-h pre-tx aggregates of labs, vitals, oxygen support, fluid balance,
     drug exposures, Charlson, admission features).
   - `temporal_{train,val,test}_model_ready_v2.npz` — `(N, T, F)` tensor of
     irregular time-series channels with mask.
   - `notes_clinicalbert_rr_{train,val,test}.npy` — `(N, 768)`
     ClinicalBERT mean-pool embeddings of the RR snippet from clinical
     notes.

The label and feature extraction code (the SQL/Python that joined the raw
PhysioNet tables into these matrices) is not in this repo. If you want to
reproduce from scratch, open an issue and I'll share extraction notes
through a credentialed channel.

Model weights (`*.pt`) are derivative of MIMIC and are not redistributed
for the same reason.

---

## Reproducing the results

Assuming the data files above are present in the working directory:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Phase 4 — vaso-cohort 7d mortality
python3 resp_mortality_deep_model.py

# Audit: label/leakage/censoring sanity checks
python3 audit_step1.py
python3 audit_step1c.py
```

Runs in ≈ 30 min on an M-series Mac (CPU/MPS) or ≈ 8 min on a single GPU.

---

## Limitations and honest framing

- **0.70 AUROC on the vasopressor-eligible sub-cohort is the headline.** A
  step-1 audit ([`audit_step1c.py`](audit_step1c.py)) confirmed labels are
  not the problem: zero subject overlap across splits, 100 % of positives
  have a death event within `[0, 7]` days of `tx_start`, no univariate
  feature with `|AUROC − 0.5| > 0.30`. The structural cap is that
  **17–22 % of negatives are subjects who died in the 8–30-day window** —
  physiologically these look like positives, so a binary 7-day endpoint
  loses signal at the boundary. A discrete-time hazard or Cox formulation
  would relax this ceiling and is the most defensible next step.
- **Censoring is bounded but not zero:** 13–15 % of negatives were
  discharged alive within 7 days with no recorded `dod`. Most are true
  survivors, but the dataset cannot adjudicate out-of-hospital deaths.
- **Prevalence-adjusted comparison matters more than absolute AUROC.** The
  primary scientific claim is the Δ-vs-LightGBM at matched prevalence
  within each phase, not the headline number.

---

## Status

**Completed M.S. capstone**, submitted May 2026 (Montclair State University).
This repository is the public-facing portfolio version: code only, no data
or weights, with the audit additions made after submission.

Follow-on ideas if revisited: SOFA / norepinephrine-equivalent feature
engineering, full pre-tx note window (vs RR-only embeddings), Transformer
temporal encoder with time-aware masking, discrete-time hazard head.

---

## Author

Asongwe Mutah — Recent M.S. Computer Science (Montclair State, May 2026);
7+ years in clinical laboratory + healthcare data; transitioning to
clinical ML / healthcare AI.

## License

Code is released under the [MIT License](LICENSE). MIMIC-IV data and any
derived data artefacts (model weights, prediction tables) remain governed
by the PhysioNet Credentialed Health Data Use Agreement and are **not**
redistributed by this repository.
