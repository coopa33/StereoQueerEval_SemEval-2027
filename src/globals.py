TASKS = ["stereotype", "hate_speech", "target"]
INPUTS = ["yt_comment", "yt_title", "yt_description"]
CONTEXTS = ["yt_title", "yt_description"]

# Columns of the multi-label `target` vector: scope (exactly one), then identities (one or more)
TARGET_CLASSES = ["group", "individual"]
IDENTITY_CLASSES = [
    "l", "g", "b", "t", "q", "i", "a", "nb", "lgbtqia+"
]
MAX_LEN = 256

# Distribution-balanced loss, Huang et al. (2021) Reuters settings
DB_ALPHA, DB_BETA, DB_MU = 0.1, 10.0, 0.9  # smoothing of the re-balanced weight: alpha + sigmoid(beta * (r - mu))
DB_KAPPA, DB_LAMBDA = 0.05, 2.0  # negative-tolerant regularization: class-bias scale, negative-logit scale
DB_FOCAL_GAMMA, DB_FOCAL_ALPHA = 2.0, 0.5  # focal term ("db"); alpha_t = 0.5 for positives and negatives
DB_NOFOCAL_WEIGHT = 0.5  # loss_weight of "db_nofocal" in their train.py

SEED = 42
