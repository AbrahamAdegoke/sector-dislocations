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

# Model features (all measured at the close of the event day)
FEATURES = [
    "z", "abs_z",                                   # size and direction of the dislocation
    "shock",                                        # sudden shock (-> 1) versus gradual drift (-> 1/20)
    "sector_vol_20d", "beta", "rel_mom_12_1",       # the sector
    "mkt_ret_20d", "mkt_vol_20d", "mkt_above_ma200", # the market
    "vix", "vix_chg_20d", "dispersion_20d",         # stress
    "dgs2", "slope", "slope_chg_20d",               # rates
]
SHAPE_FEATURES = ["shock"]                          # dropped in the "without shape" comparison
# Models (settings chosen on the validation set only)
LOGIT_C_GRID = [0.01, 0.1, 1.0, 10.0]   # inverse strength of the L2 penalty
RF_N_ESTIMATORS = 500
RF_MAX_DEPTH = [2, 3, 5]
RF_MIN_LEAF = [20, 50, 100]
N_PLACEBO = 5                           # label permutations for the placebo test
# Backtest
COST_BPS = 5                # per one-way trade, on the gross notional
COST_BPS_ROBUST = 10

BOOT_N_INFERENCE = 10000
HOLM_ALPHA = 0.05