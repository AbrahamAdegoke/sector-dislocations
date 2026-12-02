from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# Study universe
MARKET = "SP500"

SECTORS = [
    "INFO TECHNOLOGY",
    "ENERGY",
    "CONSUMER STAPLES",
    "MATERIALS",
    "FINANCIALS",
    "HEALTH CARE",
    "CONSUMER DISCRETIONARY",
    "INDUSTRIALS",
    "UTILITIES",
]