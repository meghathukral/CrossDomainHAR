"""Centralised path configuration for the Cross-Domain HAR codebase.

Override the defaults via environment variables before running any stage:

    export CDH_DATA_ROOT=/path/to/data_preparation
    export CDH_MODEL_ROOT=/path/to/trained_models

The defaults assume you are running from the repository root and that data /
checkpoints sit alongside the source tree.
"""
import os


def _repo_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def data_root() -> str:
    """Root directory containing each dataset's preprocessing outputs
    (`<DATA_ROOT>/<dataset>/all_data/...`)."""
    return os.environ.get("CDH_DATA_ROOT", os.path.join(_repo_root(), "data_preparation"))


def model_root() -> str:
    """Root directory for all trained model checkpoints
    (teachers, students, few-shot fine-tuned heads)."""
    return os.environ.get("CDH_MODEL_ROOT", os.path.join(_repo_root(), "trained_models"))
