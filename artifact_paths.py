"""Shared locations for generated experiment artifacts."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
SCORES_DIR = RESULTS_DIR / "scores"
ANALYSIS_DIR = RESULTS_DIR / "score_analysis"
EMBEDDING_RESULTS_DIR = RESULTS_DIR / "embedding_cv"


def ensure_parent(path):
    """Create the parent directory for an artifact and return its path as text."""
    artifact = Path(path)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    return str(artifact)
