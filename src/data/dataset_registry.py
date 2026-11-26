"""
Dataset Registry - Implementation Plan §3.5
Hard-codes which data sources each phase may access.
Any code that tries to load a source outside its assigned phase raises an explicit error.
This makes the Phase 1 / Phase 2 / fairness-eval separation structurally impossible to violate.
"""

from pathlib import Path

ROOT = Path("D:/projects/final_year_project")

# Canonical source paths
_SOURCES = {
    "ISIC_2019_Training_Input": ROOT / "dataset/ISIC_2019_Training_Input/ISIC_2019_Training_Input",
    "ISIC_2019_Test_Input":     ROOT / "dataset/ISIC_2019_Test_Input/ISIC_2019_Test_Input",
    "padufes":                  ROOT / "dataset/padufes",
    "ddi":                      ROOT / "dataset/ddi",
    "dermacon_in":              ROOT / "dataset/dermacon_in",
}

# Per-phase access rules (§3.5)
PHASE_1_SOURCES      = {"ISIC_2019_Training_Input"}
PHASE_2_SOURCES      = {"padufes"}
FAIRNESS_EVAL_SOURCES = {"ddi", "dermacon_in"}
ISIC_TEST_SOURCE     = "ISIC_2019_Test_Input"   # used by evaluate_on_isic_test.py ONLY


def get_source_path(source_name: str, phase: str) -> Path:
    """
    Returns the path for a data source, enforcing phase access rules.

    Args:
        source_name: One of the keys in _SOURCES
        phase: "phase_1", "phase_2", "fairness_eval", or "isic_test_eval"

    Raises:
        PermissionError: if the source is not allowed for the given phase
        ValueError: if the source name is unknown
    """
    if source_name not in _SOURCES:
        raise ValueError(
            f"Unknown data source '{source_name}'. "
            f"Valid sources: {list(_SOURCES.keys())}"
        )

    allowed = _allowed_sources(phase)
    if source_name not in allowed:
        raise PermissionError(
            f"[DatasetRegistry] Phase '{phase}' attempted to access '{source_name}'. "
            f"This phase is only allowed to use: {allowed}. "
            f"This is a hard enforcement — fix the calling code, not this check."
        )

    path = _SOURCES[source_name]
    if not path.exists():
        raise FileNotFoundError(
            f"Source '{source_name}' path does not exist on disk: {path}"
        )

    return path


def _allowed_sources(phase: str) -> set:
    if phase == "phase_1":
        return PHASE_1_SOURCES
    elif phase == "phase_2":
        return PHASE_2_SOURCES
    elif phase == "fairness_eval":
        return FAIRNESS_EVAL_SOURCES
    elif phase == "isic_test_eval":
        return {ISIC_TEST_SOURCE}
    else:
        raise ValueError(
            f"Unknown phase '{phase}'. "
            f"Valid phases: phase_1, phase_2, fairness_eval, isic_test_eval"
        )


def get_padufes_image_dirs() -> list:
    """Returns all 3 PAD-UFES-20 image subdirectories."""
    base = _SOURCES["padufes"] / "images"
    dirs = [
        base / "imgs_part_1/imgs_part_1",
        base / "imgs_part_2/imgs_part_2",
        base / "imgs_part_3/imgs_part_3",
    ]
    for d in dirs:
        if not d.exists():
            raise FileNotFoundError(f"PAD-UFES-20 image dir not found: {d}")
    return [str(d) for d in dirs]


def get_isic_train_image_dir() -> str:
    return str(get_source_path("ISIC_2019_Training_Input", "phase_1"))


def get_isic_test_image_dir() -> str:
    return str(get_source_path("ISIC_2019_Test_Input", "isic_test_eval"))


def get_isic_train_csv_paths() -> dict:
    base = ROOT / "dataset"
    return {
        "ground_truth": str(base / "ISIC_2019_Training_GroundTruth.csv"),
        "metadata":     str(base / "ISIC_2019_Training_Metadata.csv"),
    }


def get_padufes_metadata_path() -> str:
    return str(ROOT / "dataset/padufes/metadata.csv")
