TARGETS = ["stereotype", "hate_speech", "target"]
INPUTS = ["yt_comment", "yt_title", "yt_description"]
CONTEXTS = ["yt_title", "yt_description"]

# Columns of the multi-label `target` vector: scope (exactly one), then identities (one or more)
TARGET_LABELS = ["group", "individual", "l", "g", "b", "t", "q", "i", "a", "nb", "lgbtqia+"]
TARGET_LABELS = ["group", "individual", "l", "g", "b", "t", "q", "i", "a", "nb", "lgbtqia+"]
MAX_LEN = 256

SEED = 42
