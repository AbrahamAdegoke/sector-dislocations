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

# Event study and target
HORIZONS = [5, 10, 20, 40, 60]        # trading days after the event
H = 20                              # set after notebook 03, from the training period only

# Chronological split
TRAIN_END = "2014-12-31"              # H chosen here
VAL_END = "2019-12-31"                # model settings and decision threshold chosen here; test = 2020 onwards

# Evaluation
SEED = 42
BOOT_N = 1000                         # bootstrap replications
BOOT_FREQ = "Q"                       # block bootstrap: resample whole quarters of events