"""Read-only checks on Group 12's GitHub snapshot ac4e5b9. Run with Python 3.11+ and NumPy.

The optional --cases PATH writes a new, local, non-blind error review. It never fills ratings.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent / "github-project"
sys.path.insert(0, str(ROOT / "src"))
from urdu_assistant.stats import paired_bootstrap

OUT = ROOT / "results_v2"
DATA = ROOT / "data/processed/data_v2"
P4 = OUT / "phase4_scores/per_item"
P5 = OUT / "phase5_scores/per_item"
GENERATED = OUT / "phase4_generations/llama8b_qlora/zero_shot"


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def index(path):
    data = rows(path)
    result = {r["id"]: r for r in data}
    assert len(result) == len(data), path
    return result


def checks():
    count = 0
    for file in sorted((ROOT / "data/manifests").glob("*.json")):
        manifest = json.loads(file.read_text(encoding="utf-8"))
        files = manifest["files"]
        for entry in (files.values() if isinstance(files, dict) else files):
            path = ROOT / entry["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path
            assert len(rows(path)) == entry["rows"], path
            count += 1
    print("Verified files against manifests", count)
    for task, train in [("qa", "train_main"), ("summary", "train"), ("instruction", "train")]:
        sets = [set(index(DATA / f"{task}_{name}.jsonl")) for name in (train, "dev", "test")]
        assert sum(map(len, sets)) == len(set.union(*sets))
        print(task, "disjoint IDs in train, dev and test", list(map(len, sets)))
    smoke = json.loads((ROOT / "data/manifests/frozen_eval_v1.json").read_text())["original_smoke_ids"]
    for task, metric in [("qa", "token_f1"), ("summarization", "rougeL")]:
        for system in ["hist_llama8b_nf4__historical", "llama8b_qlora__zero_shot", "threshold"]:
            if system == "threshold" and task != "qa":
                continue
            path = P5 / "llama8b_qlora__frozen.jsonl" if system == "threshold" else P4 / f"{system}__{task}_frozen.jsonl"
            scores = [r["token_f1_threshold" if system == "threshold" else metric]
                      for r in rows(path) if r["id"] not in smoke[task]]
            print("Midterm slice with v2 scoring", task, system, len(scores), round(100 * mean(scores), 2))


def diagnose():
    qa = index(DATA / "qa_test.jsonl")
    base = index(P4 / "llama8b_bf16__zero_shot__qa_test.jsonl")
    greedy = index(P4 / "llama8b_qlora__zero_shot__qa_test.jsonl")
    tuned = index(P5 / "llama8b_qlora__test.jsonl")
    assert qa.keys() == base.keys() == greedy.keys() == tuned.keys()
    answerable = [i for i in base if not qa[i]["is_impossible"]]
    recovered = [tuned[i]["token_f1_threshold"] for i in answerable
                 if greedy[i]["abstained"] and not tuned[i]["abstain"]]
    print("New answers on answerable items", Counter("full" if f == 1 else "partial" if f else "zero" for f in recovered))
    print("New answers on unanswerable items", sum(qa[i]["is_impossible"] and greedy[i]["abstained"]
                                                 and not tuned[i]["abstain"] for i in qa))
    print("Post-hoc answerable-only paired bootstrap, threshold system minus greedy control",
          paired_bootstrap([100 * tuned[i]["token_f1_threshold"] for i in answerable],
                           [100 * base[i]["token_f1"] for i in answerable]))
    print("QA outputs with ASCII letters", sum(bool(re.search("[a-zA-Z]", r["prediction"])) for r in tuned.values()))
    print("Answerable items where every reference contains ASCII letters",
          sum(all(re.search("[a-zA-Z]", a) for a in qa[i]["answers"]) for i in answerable))
    roman = defaultdict(dict)
    for row in rows(OUT / "phase6_generations/llama8b_qlora/qa_conditions.jsonl"):
        assert row["id"] not in roman[row["condition"]]
        roman[row["condition"]][row["id"]] = row
    native, pipe = roman["urdu"], roman["roman_pipeline"]
    assert len(roman) == 9 and len(native) == 300 and all(set(v) == set(native) for v in roman.values())
    assert all(qa[i]["question"] == native[i]["question"] for i in native)
    same = [i for i in native if native[i]["prompt_sha1"] == pipe[i]["prompt_sha1"]]
    changed = [i for i in same if native[i]["prediction"] != pipe[i]["prediction"]]
    print("Clean pipeline and Urdu with matching prompt hashes", len(same), "different outputs", changed)
    return qa, greedy, tuned, roman


def case_review(path, qa, greedy, tuned, roman):
    """Select five records per diagnostic, ordered by a stable hash within each group."""
    groups = []
    used = set()

    def select(name, prompt, candidates, fields):
        pool = set(candidates) - used
        selected = sorted(pool, key=lambda i: hashlib.sha256(i.encode()).digest())[:5]
        assert len(selected) == 5, name
        used.update(selected)
        groups.append((name, prompt, [(i, fields(i)) for i in selected]))

    def qa_fields(i):
        return [("Question", qa[i]["question"]), ("Reference", " | ".join(qa[i]["answers"]) or "Labelled unanswerable"),
                ("QLoRA", greedy[i]["scored_text"]), ("QLoRA with threshold", tuned[i]["prediction"]),
                ("Source", qa[i]["context"])]

    select("Answerable question refused", "Find the supporting phrase. Is the reference really supported?",
           (i for i in qa if not qa[i]["is_impossible"] and tuned[i]["abstain"]), qa_fields)
    select("New answer on a question labelled unanswerable", "Check whether the passage supports the new answer or the label needs review.",
           (i for i in qa if qa[i]["is_impossible"] and greedy[i]["abstained"] and not tuned[i]["abstain"]), qa_fields)
    select("Answer with zero token overlap", "Distinguish a wrong span from a valid alternative or a faulty reference.",
           (i for i in qa if not qa[i]["is_impossible"] and not tuned[i]["abstain"] and not tuned[i]["token_f1_threshold"]), qa_fields)
    scores = index(OUT / "phase6_scores/per_item/llama8b_qlora.jsonl")
    select("Roman pipeline lost F1", "Check names, numbers and meaning. Matching prompt hashes suggest a generation difference.",
           (i for i, r in scores.items() if not r["is_impossible"] and r["f1_urdu"] > r["f1_roman_pipeline"]),
           lambda i: [("Urdu question", qa[i]["question"]), ("Synthetic Roman", roman["roman_direct"][i]["question"]),
                      ("Back-transliterated", roman["roman_pipeline"][i]["question"]),
                      ("Urdu-condition answer", roman["urdu"][i]["prediction"]),
                      ("Pipeline answer", roman["roman_pipeline"][i]["prediction"]),
                      ("Reference", " | ".join(qa[i]["answers"])), ("Source", qa[i]["context"])])
    summary = index(DATA / "summary_test.jsonl")
    generated = index(GENERATED / "summarization_test.jsonl")
    select("Summary with ROUGE-L below 15", "Compare the main event, people, numbers and dates with the article. A paraphrase may score poorly.",
           (r["id"] for r in rows(P4 / "llama8b_qlora__zero_shot__summarization_test.jsonl") if r["rougeL"] < 0.15),
           lambda i: [("Reference", summary[i]["summary"]), ("QLoRA summary", generated[i]["prediction"]),
                      ("Source", summary[i]["text"])])
    instructions = index(DATA / "instruction_test.jsonl")
    outputs = index(GENERATED / "instruction_test.jsonl")
    select("Classification or sentiment label absent", "Check whether the model selected a different label, used a synonym or missed the instruction.",
           (r["id"] for r in rows(P4 / "llama8b_qlora__zero_shot__instruction_test.jsonl") if r.get("label_match") == 0),
           lambda i: [("Instruction", instructions[i]["instruction"]), ("Reference", instructions[i]["output"]),
                      ("QLoRA response", outputs[i]["prediction"])])
    html = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Group 12 · Error review</title>
<style>body{max-width:850px;margin:auto;padding:2rem 5%;font:17px/1.55 system-ui;background:#f5f6f2;color:#142d34}
h1,h2{line-height:1.24}h2{margin-top:2.5rem;border-top:2px solid #177565;padding-top:1rem}
details{background:white;padding:.75rem 1rem;border:1px solid #d6dfdb;margin:.55rem 0;border-radius:5px}
summary{cursor:pointer;font-weight:600;color:#075d56;overflow-wrap:anywhere}dt{font-size:14px;font-weight:700;color:#496361}
dd{font:21px/1.9 "Noto Naskh Arabic","Segoe UI",sans-serif;margin:0 0 1rem;white-space:pre-line;overflow-wrap:anywhere}
code{font-size:14px;color:#55696a}a{color:#075d56}@media print{details>*{display:block}}</style>
<main><b>GROUP 12 · AC4E5B9</b><h1>30 cases for qualitative review</h1>
<p>These are diagnostic examples from the saved test predictions. Five cases per group were selected by
sorting eligible IDs by SHA-256 and skipping previously selected IDs. The sample is deliberately uneven
relative to the test population. It cannot estimate error rates.</p>
<p>Open each case and check the evidence. Record the ID, failure type, supporting text and any disagreement
in your notes. These cases expose model names. Keep them separate from blind human ratings.</p>''']
    for k, (name, _, _) in enumerate(groups, 1):
        html.append(f'<a href="#g{k}">{k}. {escape(name)}</a><br>')
    for k, (name, guidance, items) in enumerate(groups, 1):
        html.append(f'<h2 id="g{k}">{k}. {escape(name)}</h2><p>{escape(guidance)}</p>')
        for j, (i, fields) in enumerate(items, 1):
            html.append(f'<details><summary>Case {(k-1)*5+j:02d} &nbsp; <code>{escape(i)}</code></summary><dl>')
            for label, value in fields:
                html.append(f'<dt>{escape(label)}</dt><dd dir="auto">{escape(value)}</dd>')
            html.append('</dl></details>')
    with path.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(html) + "</main></html>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path)
    args = parser.parse_args()
    checks()
    data = diagnose()
    if args.cases:
        case_review(args.cases, *data)
