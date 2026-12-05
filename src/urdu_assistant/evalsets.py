"""Locate, verify and load the evaluation splits used from Phase 3 onward.

The same loader is used on the GPU machine (generation) and locally (scoring),
so both sides always read byte-identical, hash-verified files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .io_utils import read_jsonl, sha256_file

TASKS = ("qa", "summarization", "instruction")
SPLIT_FILE = {
    ("qa", "test"): "qa_test",
    ("qa", "dev"): "qa_dev",
    ("summarization", "test"): "summary_test",
    ("summarization", "dev"): "summary_dev",
    ("instruction", "test"): "instruction_test",
    ("instruction", "dev"): "instruction_dev",
}
TRAIN_FILE = {"qa": "qa_train_main", "summarization": "summary_train", "instruction": "instruction_train"}
FROZEN_FILE = {"qa": "frozen/uqa_eval_100.jsonl", "summarization": "frozen/xlsum_urdu_test_50.jsonl"}


def _verified_path(root: Path, entry: Dict) -> Path:
    path = root / entry["path"]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run the Phase 2 build (or git pull) first.")
    digest = sha256_file(path)
    if digest != entry["sha256"]:
        raise ValueError(f"{path} does not match its manifest ({digest} != {entry['sha256']}). Do not edit data files.")
    return path


def load_split(root: Path, data_manifest: Dict, frozen_manifest: Dict, task: str, split: str) -> List[Dict]:
    """Rows of one evaluation split, each with a unique ``id``. Hash-verified."""
    root = Path(root)
    if split == "frozen":
        rel = FROZEN_FILE[task]
        entry = next(e for e in frozen_manifest["files"] if e["path"] == rel)
        rows = read_jsonl(_verified_path(root, entry))
        if task == "summarization":
            rows = [{**r, "id": r["gem_id"]} for r in rows]
        return rows
    return read_jsonl(_verified_path(root, data_manifest["files"][SPLIT_FILE[(task, split)]]))


def load_train(root: Path, data_manifest: Dict, task: str) -> List[Dict]:
    return read_jsonl(_verified_path(Path(root), data_manifest["files"][TRAIN_FILE[task]]))


def load_manifests(root: Path, data_manifest_rel: str, frozen_manifest_rel: str):
    root = Path(root)
    data = json.loads((root / data_manifest_rel).read_text(encoding="utf-8"))
    frozen = json.loads((root / frozen_manifest_rel).read_text(encoding="utf-8"))
    return data, frozen


def predictions_path(output_dir: Path, model_key: str, setting: str, task: str, split: str) -> Path:
    return Path(output_dir) / model_key / setting / f"{task}_{split}.jsonl"


def model_runs(config: Dict, model_key: str) -> Dict[str, Dict[str, List[str]]]:
    """``{setting: {task: [splits]}}`` for one model: its own ``runs`` if the config gives
    one (the 8B models on the 4 GB GPU run a reduced plan), else the global ``runs``."""
    return config["models"][model_key].get("runs") or config["runs"]
