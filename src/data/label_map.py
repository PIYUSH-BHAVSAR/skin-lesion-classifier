"""
Label Harmonization Maps - Implementation Plan §3.1
Defines canonical label mappings and target class list.
"""

# ISIC 2019 labels are already in canonical form
ISIC_LABEL_MAP = {
    "MEL":  "MEL",
    "NV":   "NV",
    "BCC":  "BCC",
    "AK":   "AK",
    "BKL":  "BKL",
    "DF":   "DF",
    "VASC": "VASC",
    "SCC":  "SCC",
    # UNK is intentionally NOT mapped — dropped in Phase 3 §3.2
}

# PAD-UFES-20 uses different naming conventions
PADUFES_LABEL_MAP = {
    "MEL": "MEL",
    "NEV": "NV",
    "BCC": "BCC",
    "ACK": "AK",
    "SEK": "BKL",
    "SCC": "SCC",
    # DF and VASC are absent from PAD-UFES-20 entirely
}

# 8 canonical classes, fixed order — used as the index reference everywhere
TARGET_CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]

# 6 classes present in PAD-UFES-20 (no DF, no VASC)
PADUFES_CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL"]
PADUFES_CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(PADUFES_CLASSES)}

# Index lookup
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(TARGET_CLASSES)}
IDX_TO_CLASS = {idx: cls for cls, idx in CLASS_TO_IDX.items()}

# Malignancy grouping for 3-tier risk output (§1.1 of plan)
CANCER_CLASSES     = ["MEL", "BCC", "SCC"]
PRECANCER_CLASSES  = ["AK"]
BENIGN_CLASSES     = ["NV", "BKL", "DF", "VASC"]
