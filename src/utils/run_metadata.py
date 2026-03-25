from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from src.utils.io import ensure_dir, read_json, write_json


def get_git_commit(repo_root: str | Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def build_run_manifest_entry(
    *,
    experiment_name: str,
    command: list[str],
    model_name: str,
    seed: int,
    deviations: list[str],
) -> dict[str, Any]:
    return {
        "experiment_name": experiment_name,
        "command": command,
        "model_name": model_name,
        "seed": seed,
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": get_git_commit(Path.cwd()),
        "deviations": deviations,
    }


def append_run_manifest(root_dir: str | Path, entry: dict[str, Any]) -> None:
    summary_dir = ensure_dir(Path(root_dir) / "summary")
    path = summary_dir / "run_manifest.json"
    if path.exists():
        payload = read_json(path)
        if not isinstance(payload, list):
            payload = [payload]
    else:
        payload = []
    payload = [row for row in payload if row.get("experiment_name") != entry.get("experiment_name")]
    payload.append(entry)
    write_json(path, payload)
