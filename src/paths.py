from pathlib import Path

P_ROOT = Path(__file__).resolve().parents[1]
P_SRC = P_ROOT / "src"
P_DATA = P_ROOT / "data"
P_RAW = P_DATA / "raw"
P_PROC = P_DATA / "processed"
P_NB = P_ROOT / "notebooks"
P_OUT = P_ROOT / "outputs"

# Data paths

RAW_DATA_DICT = {
    "EN": "StereoQueerEval_EN_training.tsv",
    "NL": "StereoQueerEval_NL_training.tsv",
    "IT": "StereoQueerEval_IT_training.tsv",
    "FA": "StereoQueerEval_Fa_development.tsv"
}
