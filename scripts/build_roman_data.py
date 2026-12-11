#!/usr/bin/env python
"""Phase 6, step 1: build the synthetic Roman Urdu QA questions and the Dakshina check set.

Small models only (two 418 M M2M100 transliterators): runs on the laptop GPU (RTX 3050) in a few
minutes, or on the CPU (slower). Reads the hash-verified QA test split; never changes existing data.

Writes (refuses to overwrite unless --overwrite):
  data/processed/phase6_roman_v1/qa_roman_300.jsonl       per item: Urdu question, clean + 3 noisy Roman
                                                          versions, and each Roman version transliterated back
  data/processed/phase6_roman_v1/dakshina_test_sample.jsonl  500 human-romanized sentences + model's Urdu
  data/manifests/phase6_roman_v1.json                     hashes, model revisions, counts

Usage:
  python scripts/build_roman_data.py
  python scripts/build_roman_data.py --dakshina-tar ~/Downloads/dakshina_dataset_v1.0.tar   # local copy
  python scripts/build_roman_data.py --skip-dakshina                                         # QA part only
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.data_prep import stable_rng  # noqa: E402
from urdu_assistant.human_eval import stratified_sample  # noqa: E402
from urdu_assistant.io_utils import sha256_file, write_json, write_jsonl  # noqa: E402
from urdu_assistant.roman import NOISE_LEVELS, add_spelling_noise, is_mostly_roman, map_punctuation_to_urdu  # noqa: E402


def log(message: str) -> None:
    print(message, flush=True)


def read_dakshina(cfg: dict, local_tar: Path | None) -> tuple[list[str], list[str]]:
    """The two line-aligned test files, streamed out of the tar (the tar itself is not kept)."""
    wanted = {cfg["native_member"]: None, cfg["roman_member"]: None}
    if local_tar:
        handle = tarfile.open(local_tar, mode="r:*")
    else:
        log(f"Streaming {cfg['url']} (about 2 GB; only the two Urdu test files are kept) ...")
        handle = tarfile.open(fileobj=urllib.request.urlopen(cfg["url"]), mode="r|*")
    with handle as tar:
        for member in tar:
            if member.name in wanted:
                wanted[member.name] = tar.extractfile(member).read().decode("utf-8").splitlines()
                log(f"  found {member.name} ({len(wanted[member.name])} lines)")
                if all(v is not None for v in wanted.values()):
                    break
    if any(v is None for v in wanted.values()):
        raise SystemExit(f"Dakshina files not found in the archive: {[k for k, v in wanted.items() if v is None]}")
    native, roman = wanted[cfg["native_member"]], wanted[cfg["roman_member"]]
    if len(native) != len(roman):
        raise SystemExit("Dakshina native and roman files are not line-aligned.")
    return native, roman


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase6_roman.yaml")
    parser.add_argument("--dakshina-tar", type=Path, default=None, help="use a local copy of the Dakshina tar")
    parser.add_argument("--skip-dakshina", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source = yaml.safe_load((PROJECT_ROOT / config["source_config"]).read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / config["data_dir"]
    manifest_path = PROJECT_ROOT / config["manifest"]
    if manifest_path.exists() and not args.overwrite:
        raise SystemExit(f"{manifest_path.relative_to(PROJECT_ROOT)} exists; Phase 6 data is already built "
                         "(use --overwrite only before any Phase 6 generation).")
    seed, xl = config["seed"], config["transliteration"]

    from urdu_assistant.transliteration import ROMAN_TAG, URDU_TAG, Transliterator, roman_to_urdu_mixed

    # 1. Items
    data_manifest, frozen_manifest = evalsets.load_manifests(PROJECT_ROOT, source["data_manifest"], source["frozen_manifest"])
    rows = evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, "qa", config["items"]["split"])
    items = stratified_sample(rows, lambda r: "unanswerable" if r["is_impossible"] else "answerable",
                              {"answerable": config["items"]["answerable"], "unanswerable": config["items"]["unanswerable"]},
                              stable_rng(seed, "phase6_items"))
    log(f"{len(items)} QA test items selected")

    # 2. Urdu -> Roman (clean), then rule-based noise
    t0 = time.time()
    to_roman = Transliterator(xl["tokenizer"], xl["urdu_to_roman"], URDU_TAG, ROMAN_TAG, xl["max_tokens"])
    log(f"Urdu->Roman model on {to_roman.device}")
    roman = to_roman([r["question"] for r in items], xl["batch_size"])
    del to_roman
    records = []
    for row, rom in zip(items, roman):
        rec = {"id": row["id"], "is_impossible": bool(row["is_impossible"]), "q_urdu": row["question"],
               "q_roman_clean": rom["text"], "roman_hit_limit": rom["hit_limit"], "roman_input_cut": rom["input_cut"],
               "roman_is_latin": is_mostly_roman(rom["text"])}
        for k in NOISE_LEVELS:
            noisy, changed = add_spelling_noise(rom["text"], float(config["noise"][k]), stable_rng(seed, f"noise{k}:{row['id']}"))
            rec[f"q_roman_noisy{k}"], rec[f"noisy{k}_words_changed"] = noisy, changed
        records.append(rec)
    log(f"Romanised + noise in {time.time() - t0:.0f}s; not mostly Latin: {sum(not r['roman_is_latin'] for r in records)}")

    # 3. Roman -> Urdu (the pipeline's input step) for every Roman version
    to_urdu = Transliterator(xl["tokenizer"], xl["roman_to_urdu"], ROMAN_TAG, URDU_TAG, xl["max_tokens"])
    for variant in ["clean"] + [f"noisy{k}" for k in NOISE_LEVELS]:
        back = roman_to_urdu_mixed(to_urdu, [r[f"q_roman_{variant}"] for r in records], xl["batch_size"])
        for rec, text in zip(records, back):
            rec[f"q_back_{variant}"] = text
    log("Back-transliteration done")

    # 4. Dakshina (human romanizations) -> Urdu
    dakshina = []
    if not args.skip_dakshina:
        native, rom = read_dakshina(config["dakshina"], args.dakshina_tar)
        pairs = [(i, n, r) for i, (n, r) in enumerate(zip(native, rom)) if n.strip() and r.strip()]
        rng = stable_rng(seed, "dakshina_sample")
        chosen = sorted(rng.sample(pairs, min(config["dakshina"]["sample"], len(pairs))))
        preds = to_urdu([r for _, _, r in chosen], xl["batch_size"])
        dakshina = [{"line": i, "roman": r, "reference_urdu": n, "prediction_urdu": map_punctuation_to_urdu(p["text"]),
                     "hit_limit": p["hit_limit"], "input_cut": p["input_cut"]} for (i, n, r), p in zip(chosen, preds)]
        log(f"Dakshina: {len(dakshina)} sentences transliterated")

    qa_path = out_dir / "qa_roman_300.jsonl"
    write_jsonl(qa_path, records)
    files = {"qa_roman": {"path": str(qa_path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(qa_path), "rows": len(records)}}
    if dakshina:
        d_path = out_dir / "dakshina_test_sample.jsonl"
        write_jsonl(d_path, dakshina)
        files["dakshina"] = {"path": str(d_path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(d_path), "rows": len(dakshina)}
    write_json(manifest_path, {
        "version": config["version"], "seed": seed, "source_data_manifest_version": data_manifest["version"],
        "transliteration": xl, "noise": config["noise"], "dakshina": config["dakshina"] if dakshina else None,
        "files": files,
        "flags": {"roman_hit_limit": sum(r["roman_hit_limit"] for r in records),
                  "roman_not_latin": sum(not r["roman_is_latin"] for r in records),
                  "dakshina_hit_limit": sum(d["hit_limit"] for d in dakshina)},
    })
    log(f"Written: {qa_path.relative_to(PROJECT_ROOT)}, manifest {manifest_path.relative_to(PROJECT_ROOT)}")
    log("Look at a few rows before generating (e.g. head -3 of the JSONL). Next: python scripts/generate_roman_qa.py --smoke")
    return 0


if __name__ == "__main__":
    sys.exit(main())
