# Group01_Data_Analysis — Precision Agriculture Monitoring Using Machine Learning Models (Part 1)

**Group:** `Group01`  
**Team Members:** BENRAHMOUNE Anes & KADDOUR Abdelmalek Islam  
**Program / Academic Year:** ING2 — Academic Year 2026–2027  
**Target Column:** `environmental_condition` (`Optimal`, `Dry_Stress`, `Adverse`, `High_Humidity`, `Heat_Stress`)  
**Scope:** Part 1 complete (Phases 1–4, Steps 1–11). Part 2 (Steps A–E) is deferred; `Data/processed/test_index.csv` (`2,990` rows) was never accessed during Part 1 modeling (`final_test_accessed = False`).

---

## 1. Directory Contents

```text
Group01_Data_Analysis/
├── README.md
├── requirements.txt
├── Report/
│   ├── Group01_Report.pdf               # Complete Part 1 technical report (PDF)
│   ├── Group01_Report.docx              # Editable Word document
│   ├── spatial_group_decision.md        # Step 2 / Step 8 spatial validation decision
│   └── phase3_decision_report.md        # Phase 3 split & target leakage audit report
├── Presentation/
│   ├── Group01_Presentation.pptx        # Oral defense slides (PPTX)
│   └── Group01_Presentation.pdf         # Exported PDF slides
├── Source_Code/
│   ├── __init__.py
│   ├── config.py                        # Paths, immutable SHA-256 baseline & domain rules
│   ├── phase1_prepare_data.py           # Phase 1 integrity audit, cleaning & EDA
│   ├── phase2_temporal_spatial.py       # Phase 2 time-axis, spatial, seasonality & lead-lag
│   ├── phase3_build_splits.py           # Phase 3 dev/gap/test & CV split generation
│   ├── phase4_config.py                 # Immutable feature sets A/B/C & model specs
│   ├── preprocessing.py                 # Fold-safe ColumnTransformer + Pipeline builders
│   ├── phase4_2_benchmark.py            # Controlled 40-config (1,400-fit) CV benchmark
│   ├── temporal_features.py             # Step 10 dev-only hour_sin & hour_cos generator
│   ├── phase4_c5_experiment.py          # Step 11.2 C5 diurnal experiment (315 fits)
│   ├── phase4_c5_official_5cfg.py       # Official 5-config C5 extraction
│   └── Part1_Workflow_Walkthrough.ipynb # Executable read-only Part 1 walkthrough notebook
├── Data/
│   ├── raw/precision_agriculture_dataset.csv   # Original immutable CSV (15,000 x 32)
│   └── processed/                              # data_clean, metadata, splits, manifests, temporal_features
└── Results/
    ├── Figures/                         # All 18 generated figures (.png and .pdf)
    └── Tables/                          # All EDA, diagnostic, split, Phase 4.2 & C5 CSV/JSON files
```

---

## 2. Environment Setup & Reproducibility Commands

- **Verified Runtime:** Python `3.14.3` | **Random Seed:** `random_state = 42`
- **Raw Dataset SHA-256:** `f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Pin single-threaded BLAS on Windows (recommended for memory stability)
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"

# 3. Reproduce full Part 1 workflow from Group01_Data_Analysis/
python -m Source_Code.phase1_prepare_data
python -m Source_Code.phase2_temporal_spatial
python -m Source_Code.phase3_build_splits --dev-test-rule ratio:0.80 --stratified-mode 10x3 --prediction-horizon-steps 0 --spatial-stress-test-mode none --gap-rows 48 --lookback-window-steps 0
python -m Source_Code.phase4_2_benchmark --confirm-execute
python -m Source_Code.temporal_features
python -m Source_Code.phase4_c5_experiment --confirm-execute
python -m Source_Code.phase4_c5_official_5cfg
```

---

## 3. Workflow Output Mapping Notes

- **Step 11.4 Evaluation Tables (`Results/Tables/phase4_2/`):**
  - `stratified/fold_metrics.csv` (`1,200` rows) and `temporal/fold_metrics.csv` (`200` rows)
  - `stratified/fold_predictions.csv.gz` and `temporal/fold_predictions.csv.gz` (deterministic gzip `%.10f`, `mtime=0`, kept compressed so repository files stay under 100 MB)
  - `stratified/compare_cv_results.csv`, `temporal/compare_cv_results.csv`, and combined `compare_cv_combined.csv`
- **Step 11.4 Figures (`Results/Figures/`):**
  - `confusion_matrices_set_A_B_C.{png,pdf}`, `cv_results_comparison_stratified.{png,pdf}`, `cv_results_comparison_temporal.{png,pdf}`, plus `c5_official_5cfg_comparison.{png,pdf}` and all Phase 1–2 PNG/PDF diagnostics.
