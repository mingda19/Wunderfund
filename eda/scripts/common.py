"""Shared constants/paths for the Alpha Connectome EDA scripts."""
from pathlib import Path

EDA_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = EDA_DIR.parent
DATASETS_DIR = REPO_DIR / "datasets"
TRAIN_PATH = DATASETS_DIR / "train.parquet"
VALID_PATH = DATASETS_DIR / "valid.parquet"
VALID_MASK_PATH = DATASETS_DIR / "valid_mask.parquet"

FIGURES_DIR = EDA_DIR / "outputs" / "figures"
TABLES_DIR = EDA_DIR / "outputs" / "tables"
ARTIFACTS_DIR = EDA_DIR / "artifacts"

SEQUENCE_LENGTH = 20_000
WARMUP = 99
N_FEATURES = 112

FEATURE_COLUMNS = [
    f"i{i}_{g}{j}"
    for i in range(2)
    for g, n in [("p", 22), ("v", 22), ("dp", 4), ("dv", 4)]
    for j in range(n)
]
FEATURE_COLUMNS += [f"a{i}" for i in range(8)]
assert len(FEATURE_COLUMNS) == N_FEATURES

TARGET_COLUMNS = ["t0", "t1"]

# Feature groups for grouped plotting/analysis: (label, list of columns)
def _group(inst, group, lo, hi):
    return f"i{inst}_{group}{lo}..{hi}"

FEATURE_GROUPS = {
    "i0_bid_price": [f"i0_p{j}" for j in range(0, 11)],
    "i0_ask_price": [f"i0_p{j}" for j in range(11, 22)],
    "i0_bid_vol": [f"i0_v{j}" for j in range(0, 11)],
    "i0_ask_vol": [f"i0_v{j}" for j in range(11, 22)],
    "i0_trade_price": [f"i0_dp{j}" for j in range(0, 4)],
    "i0_trade_vol": [f"i0_dv{j}" for j in range(0, 4)],
    "i1_bid_price": [f"i1_p{j}" for j in range(0, 11)],
    "i1_ask_price": [f"i1_p{j}" for j in range(11, 22)],
    "i1_bid_vol": [f"i1_v{j}" for j in range(0, 11)],
    "i1_ask_vol": [f"i1_v{j}" for j in range(11, 22)],
    "i1_trade_price": [f"i1_dp{j}" for j in range(0, 4)],
    "i1_trade_vol": [f"i1_dv{j}" for j in range(0, 4)],
    "additional": [f"a{j}" for j in range(0, 8)],
}

# dataviz reference palette (see docs/dataviz skill, references/palette.md)
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
DIVERGING = {"neg": "#e34948", "mid": "#f0efec", "pos": "#2a78d6"}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781"}
SURFACE = "#fcfcfb"
GRID = "#e1e0d9"

for d in (FIGURES_DIR, TABLES_DIR, ARTIFACTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
