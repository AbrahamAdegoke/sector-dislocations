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

# Dislocation measure
BETA_WINDOW = 252                     # one trading year to estimate alpha and beta (past data only)
CAR_WINDOW = 20                       # about one month of cumulative abnormal return
Z_WINDOW = 252                        # "normal" behaviour = the previous trading year
THRESHOLD = 1.5                       # main event threshold on |Z|; the size of Z is also a model feature
THRESHOLDS_EXPLORE = [1.5, 2.0, 2.5]  # feasibility check
COOLDOWN_EXPLORE = 20                 # minimum gap between two events of one sector while exploring