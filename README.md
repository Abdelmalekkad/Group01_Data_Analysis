# Precision Agriculture Mini-Project

Reproducible machine-learning data analysis pipeline for the Precision Agriculture dataset (`15,000 × 32`, target: `environmental_condition`), strictly gated by scientific validity and zero-leakage controls.

**Current Status:** Phases 1 and 2 (plus independent audit corrections) are **complete and verified**. **Phase 3 (splitting) and Phase 4 (modelling) have NOT started** and await instructor clarification on unresolved assignment questions.

---

## 1. Environment Setup (`.venv`)

- **Verified runtime:** Python `3.14.3`
- **Dependencies:** Pinned in [`requirements.txt`](requirements.txt) (no pre-release packages).

```powershell
# 1. Create and activate virtual environment (Windows PowerShell)
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Reproducible Execution Order

Run all scripts from the repository root (`Precision_Agriculture_Project/`):

```powershell
# Phase 1 — Raw Integrity Audit, Permanent row_id, Deterministic Cleaning & EDA
.\.venv\Scripts\python.exe -m src.phase1_prepare_data

# Phase 2 — Time Axis, Spatial/Sensor Diagnostics, Cyclostationarity & ±6h Lead-Lag
.\.venv\Scripts\python.exe -m src.phase2_temporal_spatial

# Automated Verification Suite (Phase 1 + Phase 2 numerical & leakage checks)
.\.venv\Scripts\pytest.exe -v
```

---

## 3. Project Structure

```text
Precision_Agriculture_Project/
├── AGENTS.md                        # Non-negotiable engineering & scientific rules
├── pyproject.toml                   # Pytest pythonpath configuration
├── requirements.txt                 # Pinned stable Python dependencies
├── instructions/
│   └── Detailled workfolw_Part1_Mini project.pdf
├── data/
│   ├── raw/precision_agriculture_dataset.csv   # IMMUTABLE (SHA-256 verified)
│   └── processed/
│       ├── data_clean.csv           # 15,000 x 25 (zero leakage, zero learned transforms)
│       ├── data_metadata.csv        # 15,000 x 7 (spatial/sensor/status audit metadata)
│       ├── excluded_irrigation_leakage_audit.csv  # 15,000 x 10 (audit-only leakage vars)
│       └── dataset_manifest.json    # Checksums, schemas, and unresolved ambiguities
├── src/
│   ├── config.py
│   ├── phase1_prepare_data.py
│   └── phase2_temporal_spatial.py
├── results/
│   ├── figures/                     # Phase 1 EDA + Phase 2 required figures
│   ├── tables/                      # Quality, exploratory, spatial, temporal & lead-lag CSVs
│   └── reports/                     # phase1_verification_report.md, phase2_verification_report.md
├── docs/
│   ├── audit_and_implementation_plan.md
│   ├── master_checklist.md
│   ├── spatial_group_decision.md
│   ├── independent_phase1_phase2_audit.md
│   ├── audit_issues_and_corrections.md
│   ├── phase3_readiness_recommendations.md
│   └── audit_corrections_verification.md
└── tests/
    ├── test_phase1.py
    └── test_phase2.py
```

---

## 4. Critical Dataset & Methodological Safeguards

- **Immutable raw dataset:** `data/raw/precision_agriculture_dataset.csv` (`SHA-256: f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`).
- **Direct actuation leakage excluded:** `irrigation_status`, `irrigation_amount_l`, and `water_flow_rate_l_min` match `environmental_condition == "Dry_Stress"` on `15,000 / 15,000` rows (`100%`) and are isolated in `excluded_irrigation_leakage_audit.csv`.
- **Deterministic target-rule inputs retained & flagged:** `soil_moisture_pct`, `air_temperature_c`, and `relative_humidity_pct` deterministically generate the target (`6` strict / `9` mixed inequality exceptions; all `15` lie on 2-decimal rounding boundaries). They are retained unmodified in `data_clean.csv`; simultaneous inputs do not demonstrate future forecasting.
- **Global vs within-sensor time axis:** Global timeline is exact `30 min` (`0` missing slots), whereas within-sensor intervals are irregular (`median = 630 min`; `3.32%` are `30 min`).
- **No valid geographical spatial groups:** All `30` sensors appear in all `5` zones (`0/30` fixed locations, `10/10` overlapping zone bounding boxes).
- **Cyclostationarity:** Diurnal variables follow strong 24-hour cycles; after removing 48 half-hour slot means, short-lag linear autocorrelation drops to `|r| <= 0.012`.
- **Missing reference docs:** `instructions/project_requirements.pdf`, `instructions/All files_CSV.pdf`, and `Precision Agriculture Monitoring mini_project.pdf` were unavailable during Phases 1–2.
