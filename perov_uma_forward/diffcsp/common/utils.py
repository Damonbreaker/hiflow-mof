import os
from pathlib import Path
from typing import Optional

import dotenv


def _pack_root() -> Path:
    """perov_uma_forward/ — inferred from this file location."""
    return Path(__file__).resolve().parents[2]


def load_envs(env_file: Optional[str] = None) -> None:
    if env_file is None:
        env_file = str(_pack_root() / ".env")
    if Path(env_file).is_file():
        dotenv.load_dotenv(dotenv_path=env_file, override=False)


load_envs()

# Always this folder. Never read PROJECT_ROOT from .env (avoids parent-repo confusion).
PROJECT_ROOT = _pack_root()
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)
