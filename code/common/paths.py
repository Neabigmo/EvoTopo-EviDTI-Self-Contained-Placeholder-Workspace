from __future__ import annotations

from pathlib import Path

CANONICAL_ROOT_DIR = Path("/root/DTA/github")
ROOT_DIR = CANONICAL_ROOT_DIR if CANONICAL_ROOT_DIR.exists() else Path(__file__).resolve().parents[2]
CODE_DIR = ROOT_DIR / "code"
CONFIGS_DIR = ROOT_DIR / "configs"
DOCS_DIR = ROOT_DIR / "docs"
TESTS_DIR = ROOT_DIR / "tests"
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACT_ROOTS = {
    "log": ROOT_DIR / "log",
    "report": ROOT_DIR / "report",
    "result": ROOT_DIR / "result",
    "tensorboard": ROOT_DIR / "tensorboard",
    "checkpoints": ROOT_DIR / "checkpoints",
    "mapping": ROOT_DIR / "mapping",
}
PLACEHOLDER_CATALOG_DIR = RAW_DATA_DIR / "placeholder_demo"
PLACEHOLDER_INTERIM_DIR = INTERIM_DATA_DIR / "placeholder_demo"
PLACEHOLDER_SPLIT_DIR = PROCESSED_DATA_DIR / "splits"
PLACEHOLDER_FEATURE_DIR = PROCESSED_DATA_DIR / "features"
PLACEHOLDER_BACKBONE_PATH = PLACEHOLDER_INTERIM_DIR / "placeholder_backbone.pt"
DEFAULT_FEATURE_INDEX_CSV = PLACEHOLDER_FEATURE_DIR / "index" / "feature_index.csv"
DEFAULT_SAMPLE_CSV = PLACEHOLDER_CATALOG_DIR / "samples.csv"
DEFAULT_DRUG_CSV = PLACEHOLDER_CATALOG_DIR / "drugs.csv"
DEFAULT_PROTEIN_CSV = PLACEHOLDER_CATALOG_DIR / "proteins.csv"
DEFAULT_MANIFEST_JSON = PLACEHOLDER_CATALOG_DIR / "manifest.json"


def canonicalize_path(path: Path) -> str:
    absolute = path.expanduser().resolve()
    if CANONICAL_ROOT_DIR.exists():
        try:
            relative = absolute.relative_to(ROOT_DIR)
            return str((CANONICAL_ROOT_DIR / relative).resolve())
        except ValueError:
            return str(absolute)
    return str(absolute)


def ensure_workspace() -> None:
    roots = [
        CODE_DIR,
        CONFIGS_DIR,
        DOCS_DIR,
        TESTS_DIR,
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        *ARTIFACT_ROOTS.values(),
    ]
    for path in roots:
        path.mkdir(parents=True, exist_ok=True)


def artifact_dir(kind: str, function_name: str, task_name: str) -> Path:
    if kind not in ARTIFACT_ROOTS:
        raise KeyError(f"Unknown artifact kind: {kind}")
    path = ARTIFACT_ROOTS[kind] / function_name / task_name
    path.mkdir(parents=True, exist_ok=True)
    return path
