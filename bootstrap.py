"""Add repository root and release directory to sys.path."""

import sys
from pathlib import Path

RELEASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = RELEASE_DIR if (RELEASE_DIR / "Mask2Former").is_dir() else RELEASE_DIR.parent

for path in (REPO_ROOT, RELEASE_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
