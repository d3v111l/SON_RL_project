"""Write train_meta.json next to saved PPO checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_train_meta(output_dir: Path, **fields: Any) -> Path:
    path = output_dir / "train_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fields, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_train_meta(model_path: Path) -> dict[str, Any]:
    meta = model_path.parent / "train_meta.json"
    if not meta.exists():
        return {}
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
