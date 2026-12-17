"""Single place for every setting used by the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "MLNN_assignment_data_2026A.xlsx"   # never written to
CLEAN = ROOT / "data" / "diabetes cleaned.csv"
FIGS = ROOT / "figures"
RESULTS = ROOT / "results"

SEED = 42
FOLDS = 5
ITERATIONS = 40          # randomised-search candidates per model and split
BOOTSTRAPS = 2000
SPLITS = {"70/30": 0.30, "80/20": 0.20}
TARGET = "Outcome"
