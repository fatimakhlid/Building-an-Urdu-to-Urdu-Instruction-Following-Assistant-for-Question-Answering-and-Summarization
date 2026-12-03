"""Small I/O helpers: JSONL, hashing, safe output directories, frozen-set checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> List[Dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}: invalid JSON on line {line_number}: {error}") from None
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict]) -> int:
    """Write rows atomically (temporary file, then rename). Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    temporary.replace(path)
    return count


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_output_dir(path: str | Path, overwrite: bool = False, protected: Iterable[str | Path] = ()) -> Path:
    """Create an output directory, refusing to reuse a non-empty one unless asked.

    ``protected`` lists directories that must never be written into (for example
    the historical ``results/`` folder). The check resolves symlinks.
    """
    path = Path(path).resolve()
    for guarded in protected:
        guarded = Path(guarded).resolve()
        if path == guarded or guarded in path.parents:
            raise PermissionError(f"Refusing to write inside protected directory {guarded}.")
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"{path} already contains files. Pass --overwrite or choose a new --output-dir.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def verify_frozen_files(manifest_path: str | Path, project_root: str | Path) -> List[Dict]:
    """Check each file listed in the frozen-set manifest. Raises on any mismatch."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    results = []
    for entry in manifest["files"]:
        path = Path(project_root) / entry["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Frozen file missing: {path}")
        digest = sha256_file(path)
        rows = read_jsonl(path)
        ok = digest == entry["sha256"] and len(rows) == entry["rows"]
        results.append({"path": entry["path"], "sha256": digest, "rows": len(rows), "ok": ok})
        if not ok:
            raise ValueError(
                f"{entry['path']} does not match the manifest "
                f"(expected {entry['sha256']} / {entry['rows']} rows, got {digest} / {len(rows)} rows). "
                "Restore the original file; never edit frozen data."
            )
    return results
