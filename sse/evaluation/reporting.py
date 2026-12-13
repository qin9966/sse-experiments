"""报告：把一次运行落成可追溯的文件（规范 §10 / docs/phase0/04 §7）。"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def new_run_dir(root: str | Path, phase: str, run_id: str | None = None) -> Path:
    rid = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(root) / phase / rid
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_config_snapshot(cfg, path: Path, extra: dict | None = None) -> Path:
    payload = {
        "config_hash": cfg.hash,
        "raw": cfg.raw,
        "budget": cfg.budget.as_tuple(),
        "capabilities": [c.name for c in cfg.capabilities],
        "enabled_capability_count": cfg.capability_count,
        "feedback": cfg.feedback,
        "utility": {
            "lambda_c": cfg.utility.lambda_c,
            "lambda_l": cfg.utility.lambda_l,
            "lambda_f": cfg.utility.lambda_f,
        },
        "extra": extra or {},
    }
    out = path / "config.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def write_rows(rows: list[dict], path: Path) -> Path:
    if not rows:
        raise ValueError("没有可写的结果行")
    out = path / "runs.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


def write_summary(summary: dict, path: Path, name: str = "summary.json") -> Path:
    out = path / name
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


class NumpyEncoder(json.JSONEncoder):
    def default(self, o):  # pragma: no cover - 兜底
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)
