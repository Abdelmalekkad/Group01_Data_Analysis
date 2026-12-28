"""Centralized configuration and immutable safeguards for the project."""

from pathlib import Path

# Project paths (supports both dev repo layout and Group01_Data_Analysis submission layout)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
_ROOT_DIR_NAMES: set[str] = {p.name for p in PROJECT_ROOT.iterdir() if p.is_dir()}
_SUBMISSION_LAYOUT: bool = "Results" in _ROOT_DIR_NAMES and "results" not in _ROOT_DIR_NAMES
DATA_DIR: Path = PROJECT_ROOT / ("Data" if _SUBMISSION_LAYOUT else "data")
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "precision_agriculture_dataset.csv"
PROCESSED_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / ("Results" if _SUBMISSION_LAYOUT else "results")
TABLES_DIR: Path = RESULTS_DIR / ("Tables" if _SUBMISSION_LAYOUT else "tables")
FIGURES_DIR: Path = RESULTS_DIR / ("Figures" if _SUBMISSION_LAYOUT else "figures")
REPORTS_DIR: Path = PROJECT_ROOT / ("Report" if _SUBMISSION_LAYOUT else "results/reports")
DOCS_DIR: Path = PROJECT_ROOT / ("Report" if _SUBMISSION_LAYOUT else "docs")
INSTRUCTIONS_DIR: Path = PROJECT_ROOT / "instructions"

# Verified raw dataset integrity baseline
RAW_EXPECTED_SHA256: str = (
    "f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2"
)
RAW_EXPECTED_ROWS: int = 15000
RAW_EXPECTED_COLS: int = 32
RAW_EXPECTED_BYTES: int = 3254959

# Versioning & reproducibility
SCRIPT_VERSION: str = "1.0.0"
RANDOM_SEED: int = 42
FIGURE_DPI: int = 150

# Canonical column roles
ROW_ID_COL: str = "row_id"
TIMESTAMP_COL: str = "timestamp"
TARGET_COL: str = "environmental_condition"
EXPECTED_INTERVAL_MINUTES: int = 30

# Audit/spatial/device metadata separated into data_metadata.csv
METADATA_COLS: list[str] = [
    "sensor_node_id",
    "field_zone",
    "latitude",
    "longitude",
    "sensor_status",
]

# Direct actuation/response leakage variables excluded from data_clean.csv
EXCLUDED_LEAKAGE_COLS: list[str] = [
    "irrigation_status",
    "irrigation_amount_l",
    "water_flow_rate_l_min",
]

# Raw environmental predictors involved in deterministic target generation
# (RETAINED in data_clean.csv; NOT discarded in Phase 1)
TARGET_RULE_COLS: list[str] = [
    "soil_moisture_pct",
    "air_temperature_c",
    "relative_humidity_pct",
]

# Missing-value sentinel tokens checked during raw audit (case-insensitive)
MISSING_SENTINELS: set[str] = {
    "",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    "?",
    "-",
    "--",
    "unknown",
    "missing",
    "inf",
    "-inf",
}

# Physical domain validation rules: (rule_description, min_inclusive, max_inclusive_or_exclusive, max_inclusive)
DOMAIN_RULES: dict[str, tuple[str, float, float, bool]] = {
    "latitude": ("valid latitude [-90, 90] deg", -90.0, 90.0, True),
    "longitude": ("valid longitude [-180, 180] deg", -180.0, 180.0, True),
    "air_temperature_c": ("plausible ambient air temp [-20, 60] C", -20.0, 60.0, True),
    "relative_humidity_pct": ("percentage [0, 100] %", 0.0, 100.0, True),
    "soil_temperature_c": ("plausible soil temp [-20, 70] C", -20.0, 70.0, True),
    "soil_moisture_pct": ("percentage [0, 100] %", 0.0, 100.0, True),
    "soil_ph": ("pH scale [0, 14]", 0.0, 14.0, True),
    "soil_ec_ds_m": ("non-negative electrical conductivity >= 0 dS/m", 0.0, 20.0, True),
    "nitrogen_mg_kg": ("non-negative concentration >= 0 mg/kg", 0.0, 1000.0, True),
    "phosphorus_mg_kg": ("non-negative concentration >= 0 mg/kg", 0.0, 1000.0, True),
    "potassium_mg_kg": ("non-negative concentration >= 0 mg/kg", 0.0, 1000.0, True),
    "atmospheric_pressure_hpa": ("surface pressure [870, 1085] hPa", 870.0, 1085.0, True),
    "solar_radiation_w_m2": ("solar irradiance [0, 1400] W/m2", 0.0, 1400.0, True),
    "light_intensity_lux": ("illuminance [0, 150000] lux", 0.0, 150000.0, True),
    "wind_speed_m_s": ("non-negative wind speed [0, 100] m/s", 0.0, 100.0, True),
    "wind_direction_deg": ("compass bearing [0, 360) deg", 0.0, 360.0, False),
    "rainfall_mm": ("non-negative rainfall >= 0 mm", 0.0, 500.0, True),
    "leaf_wetness_pct": ("percentage [0, 100] %", 0.0, 100.0, True),
    "co2_ppm": ("plausible ambient CO2 [250, 2000] ppm", 250.0, 2000.0, True),
    "evapotranspiration_mm": ("non-negative ET >= 0 mm", 0.0, 50.0, True),
    "irrigation_amount_l": ("non-negative water volume >= 0 L", 0.0, 10000.0, True),
    "water_flow_rate_l_min": ("non-negative flow rate >= 0 L/min", 0.0, 1000.0, True),
    "battery_level_pct": ("percentage [0, 100] %", 0.0, 100.0, True),
    "signal_strength_dbm": ("RF RSSI [-120, 0] dBm", -120.0, 0.0, True),
}

# Human-readable labels with units for figures
FEATURE_LABELS: dict[str, str] = {
    "latitude": "Latitude (°N)",
    "longitude": "Longitude (°E)",
    "air_temperature_c": "Air Temp (°C)",
    "relative_humidity_pct": "Relative Humidity (%)",
    "soil_temperature_c": "Soil Temp (°C)",
    "soil_moisture_pct": "Soil Moisture (%)",
    "soil_ph": "Soil pH",
    "soil_ec_ds_m": "Soil EC (dS/m)",
    "nitrogen_mg_kg": "Nitrogen (mg/kg)",
    "phosphorus_mg_kg": "Phosphorus (mg/kg)",
    "potassium_mg_kg": "Potassium (mg/kg)",
    "atmospheric_pressure_hpa": "Pressure (hPa)",
    "solar_radiation_w_m2": "Solar Radiation (W/m²)",
    "light_intensity_lux": "Light Intensity (lux)",
    "wind_speed_m_s": "Wind Speed (m/s)",
    "wind_direction_deg": "Wind Direction (°)",
    "rainfall_mm": "Rainfall (mm)",
    "leaf_wetness_pct": "Leaf Wetness (%)",
    "co2_ppm": r"CO$_2$ (ppm)",
    "evapotranspiration_mm": "Evapotranspiration (mm)",
    "irrigation_amount_l": "Irrigation Amount (L)",
    "water_flow_rate_l_min": "Water Flow Rate (L/min)",
    "battery_level_pct": "Battery Level (%)",
    "signal_strength_dbm": "Signal Strength (dBm)",
}

# Missing reference documents documented truthfully at runtime
MISSING_REFERENCE_DOCS: list[str] = [
    "instructions/project_requirements.pdf",
    "instructions/All files_CSV.pdf",
    "Precision Agriculture Monitoring mini_project.pdf (cited on p. 9 of available PDF)",
]

AVAILABLE_INSTRUCTION_PDF: str = (
    "instructions/Detailled workfolw_Part1_Mini project.pdf"
)

# Unresolved assignment questions (must NOT be silently resolved)
UNRESOLVED_AMBIGUITIES: list[dict[str, str]] = [
    {
        "id": "A1",
        "topic": "StratifiedKFold configuration",
        "detail": (
            "Step 6 (p. 3) specifies 10 folds x 3 repetitions (30 evaluations), "
            "whereas Step 11.1 (p. 5) specifies 5 folds."
        ),
    },
    {
        "id": "A2",
        "topic": "Development/test split ratio",
        "detail": (
            "Step 5 (p. 2) prescribes chronological [DEV][24h GAP][FINAL TEST] "
            "without stating a split ratio or cutoff date."
        ),
    },
    {
        "id": "A3",
        "topic": "Prediction horizon / task framing",
        "detail": (
            "Unspecified whether the task is concurrent classification (X_t -> y_t) "
            "or future forecasting (X_<=t -> y_t+h). Target is deterministically "
            "derived from simultaneous soil_moisture_pct, air_temperature_c, and "
            "relative_humidity_pct (modulo 6 strict-rule and 9 mixed-rule 2-decimal "
            "rounding-boundary exceptions; 15 unique boundary rows total)."
        ),
    },
    {
        "id": "A4",
        "topic": "Spatial GroupKFold conflict",
        "detail": (
            "Step 8 rule 27 instructs not to fabricate spatial groups when none are "
            "reliable; Step 11.1 lists GroupKFold by sensor_node_id and field_zone. "
            "Data show all 30 sensors appear in all 5 zones with non-fixed coords."
        ),
    },
    {
        "id": "A5",
        "topic": "Part 2 deadline inconsistency",
        "detail": (
            "Page 9 lists Part 1 deadline as '24 December 2026' and Part 2 "
            "(Steps A-E, after winter break) as '14 Janvier 2026'."
        ),
    },
    {
        "id": "A6",
        "topic": "Missing companion documents",
        "detail": (
            "instructions/project_requirements.pdf, instructions/All files_CSV.pdf, "
            "and Precision Agriculture Monitoring mini_project.pdf are absent; "
            "schemas were validated against Detailled workfolw_Part1_Mini project.pdf."
        ),
    },
    {
        "id": "A7",
        "topic": "PM2.5 template leftover",
        "detail": (
            "Step 11.1 (p. 5) and Step 11.2 (p. 6) refer to 'PM2.5', which does not "
            "exist in the dataset. Target column is environmental_condition."
        ),
    },
    {
        "id": "A8",
        "topic": "Within-sensor vs global lags",
        "detail": (
            "Step 10 mentions within-sensor lags, but individual sensor observations "
            "are irregularly spaced (median 630 min) whereas global axis is exact 30 min."
        ),
    },
]
