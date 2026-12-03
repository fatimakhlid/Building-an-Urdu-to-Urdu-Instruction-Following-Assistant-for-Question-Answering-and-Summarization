"""Thin loaders for the Hugging Face sources (network access; imported lazily).

Kept separate from ``data_prep.py`` so the pure functions can be unit-tested
without ``datasets`` or internet access.

Authentication: public datasets need no token. If a token is required, set the
environment variable ``HF_TOKEN`` (the Colab notebook copies it from Colab
Secrets). Tokens are never printed or written to disk.
"""

from __future__ import annotations

import os
from pathlib import PurePosixPath
from typing import Dict, List, Optional


def hf_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or None


def dataset_metadata(repo_id: str, revision: Optional[str]) -> Dict:
    """Resolved commit SHA, card licence and tags for a dataset repo."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo_id, revision=revision, token=hf_token())
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
    card = card.to_dict() if hasattr(card, "to_dict") else dict(card)
    return {
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_sha": info.sha,
        "card_license": card.get("license"),
        "gated": getattr(info, "gated", None),
        "tags": list(getattr(info, "tags", []) or [])[:40],
    }


def list_dataset_files(repo_id: str, revision: Optional[str]) -> List[str]:
    from huggingface_hub import HfApi

    return sorted(HfApi().list_repo_files(repo_id, repo_type="dataset", revision=revision, token=hf_token()))


def pick_split_files(files: List[str], language_dir: str, token: str) -> List[str]:
    """Parquet files under ``language_dir/`` whose file name contains ``token``.

    For ``validation`` the tokens ``val`` and ``dev`` are accepted as fallbacks.
    Raises with the available file list if nothing matches.
    """
    in_dir = [f for f in files if f.startswith(f"{language_dir}/") and f.endswith(".parquet")]
    fallbacks = {"validation": ["validation", "val", "dev"]}.get(token, [token])
    for candidate in fallbacks:
        matches = sorted(f for f in in_dir if candidate in PurePosixPath(f).name)
        if matches:
            return matches
    raise FileNotFoundError(f"No parquet file for '{token}' under {language_dir}/. Available: {in_dir}")


def load_hf_splits(repo_id: str, revision: Optional[str]) -> Dict[str, List[Dict]]:
    """All splits of a dataset as lists of dicts."""
    from datasets import load_dataset

    dataset = load_dataset(repo_id, revision=revision, token=hf_token())
    return {name: split.to_list() for name, split in dataset.items()}


def load_parquet_files(repo_id: str, revision: Optional[str], files: List[str]) -> List[Dict]:
    """Download parquet files at a pinned revision and return their rows."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    paths = [
        hf_hub_download(repo_id, filename=f, repo_type="dataset", revision=revision, token=hf_token()) for f in files
    ]
    rows = load_dataset("parquet", data_files={"rows": paths})["rows"].to_list()
    for row in rows:
        if "summary" not in row and "target" in row:
            row["summary"] = row.pop("target")
    return rows
