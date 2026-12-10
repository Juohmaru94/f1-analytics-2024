"""Project-wide paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RACE_DIR = PROCESSED_DIR / "races"  # one parquet per race, so reruns can resume
