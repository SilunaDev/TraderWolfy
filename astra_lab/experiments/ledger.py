"""Append-only experiment ledger: every run is kept, failures included."""
from __future__ import annotations
import json
from datetime import datetime, timezone
import numpy as np
from astra_lab.config import RESULTS, VERSION, config_hash


def js(o):
    if isinstance(o, dict): return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [js(v) for v in o]
    if isinstance(o, np.generic): o = o.item()
    if isinstance(o, float) and not np.isfinite(o): return None
    return o


def save(name: str, obj) -> None:
    RESULTS.mkdir(exist_ok=True); (RESULTS / f"{name}.json").write_text(json.dumps(js(obj), indent=1, default=str), encoding="utf-8")


def record(experiment: str, stage: str, config: dict, result: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    row = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": VERSION, "config_hash": config_hash(config), "experiment": experiment, "stage": stage, "config": config, "result": result}
    with open(RESULTS / f"ledger_{experiment}.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(js(row), default=str) + "\n")
