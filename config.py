from pathlib import Path

# Absolute path to the pytorch_testing directory.
# Defaults to this file's parent. Override with an explicit path when needed, e.g.:
# PROJECT_ROOT = Path("/home/nz-dgx-spark-01/Documents/Nyalazone/pytorch_testing")
PROJECT_ROOT = Path(__file__).resolve().parent


def project_path(*parts: str) -> Path:
    """Build an absolute path under PROJECT_ROOT."""
    return PROJECT_ROOT.joinpath(*parts)


def load_env_file(env_path: Path | str) -> dict[str, str]:
    """Parse a KEY=VALUE env file into a dict (isolated per caller; does not touch os.environ)."""
    path = Path(env_path)
    values: dict[str, str] = {}
    with path.open(mode="r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def env_int(cfg: dict[str, str], key: str) -> int:
    return int(cfg[key])


def env_float(cfg: dict[str, str], key: str) -> float:
    return float(cfg[key])


def env_str(cfg: dict[str, str], key: str) -> str:
    return cfg[key]


def env_bool(cfg: dict[str, str], key: str) -> bool:
    return cfg[key].strip().lower() in {"1", "true", "yes", "y", "on"}
