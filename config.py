from pathlib import Path

# Absolute path to the pytorch_testing directory.
# Defaults to this file's parent. Override with an explicit path when needed, e.g.:
# PROJECT_ROOT = Path("/home/nz-dgx-spark-01/Documents/Nyalazone/pytorch_testing")
PROJECT_ROOT = Path(__file__).resolve().parent


def project_path(*parts: str) -> Path:
    """Build an absolute path under PROJECT_ROOT."""
    return PROJECT_ROOT.joinpath(*parts)
