"""Phase 6 Roman Urdu helpers and config (written by the assistant, NOT executed by it). CPU only, no models."""

import random
import re
from pathlib import Path

import pytest
import yaml

from urdu_assistant import roman

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "phase6_roman.yaml").read_text(encoding="utf-8"))
SOURCE = yaml.safe_load((ROOT / CONFIG["source_config"]).read_text(encoding="utf-8"))


# --- script detection ---
def test_latin_ratio_and_mostly_roman():
    assert roman.latin_ratio("kya haal hai?") == 1.0
    assert roman.latin_ratio("کیا حال ہے؟") == 0.0
    assert roman.latin_ratio("123 ?") == 0.0
    assert roman.is_mostly_roman("Pakistan ka dar-ul-hakoomat kya hai?")
    assert not roman.is_mostly_roman("پاکستان کا دارالحکومت کیا ہے؟")


def test_split_script_runs_keeps_text_and_order():
    text = "آپ kaise ho? ٹھیک"
    runs = roman.split_script_runs(text)
    assert "".join(seg for _, seg in runs) == text
    assert [is_latin for is_latin, _ in runs] == [False, True, False]
    assert runs[1][1] == "kaise ho? "


def test_split_script_runs_single_script():
    assert roman.split_script_runs("kya haal hai") == [(True, "kya haal hai")]
    assert roman.split_script_runs("") == []


# --- punctuation ---
def test_punctuation_mapping_leaves_decimals():
    assert roman.map_punctuation_to_urdu("کیا? 3.5 ٹھیک, ہے.") == "کیا؟ 3.5 ٹھیک، ہے۔"


# --- spelling noise ---
def test_noise_probability_zero_changes_nothing():
    text = "Aap kal kahan ja rahe hain?"
    assert roman.add_spelling_noise(text, 0.0, random.Random(1)) == (text, 0)


def test_noise_is_reproducible_and_keeps_punctuation():
    text = "Aap kal kahan ja rahe hain?"
    a = roman.add_spelling_noise(text, 1.0, random.Random(5))
    b = roman.add_spelling_noise(text, 1.0, random.Random(5))
    assert a == b
    assert a[0].endswith("?") and a[1] >= 1
    assert len(a[0].split()) == len(text.split())          # never adds or removes words


def test_noisy_word_examples():
    assert roman.noisy_word("baat", random.Random(0)) == "bat"   # both applicable changes give "bat"
    assert roman.noisy_word("xyz", random.Random(0)) == "xyz"    # nothing applies
    assert roman.noisy_word("wapas", random.Random(3)) != "wapas"


def test_noise_rejects_bad_probability():
    with pytest.raises(ValueError):
        roman.add_spelling_noise("kya", 1.5, random.Random(0))


# --- conditions ---
def test_condition_fields():
    assert roman.question_field("urdu") == "q_urdu"
    assert roman.question_field("roman_direct") == "q_roman_clean"
    assert roman.question_field("roman_pipeline") == "q_back_clean"
    assert roman.question_field("noisy2_direct") == "q_roman_noisy2"
    assert roman.question_field("noisy3_pipeline") == "q_back_noisy3"
    with pytest.raises(ValueError):
        roman.question_field("noisy_direct")
    assert len(roman.CONDITIONS) == 9 and len(set(roman.CONDITIONS)) == 9


# --- CER buckets ---
def test_cer_buckets():
    edges = [5, 15, 30]
    assert roman.bucket_labels(edges) == ["[0,5)", "[5,15)", "[15,30)", "[30,inf)"]
    assert roman.cer_bucket(0.0, edges) == "[0,5)"
    assert roman.cer_bucket(5.0, edges) == "[5,15)"
    assert roman.cer_bucket(99.0, edges) == "[30,inf)"
    with pytest.raises(ValueError):
        roman.cer_bucket(-1.0, edges)


# --- config ---
def test_config_conditions_match_code():
    assert list(CONFIG["conditions"]) == list(roman.CONDITIONS)
    assert sorted(CONFIG["noise"]) == list(roman.NOISE_LEVELS)
    probs = [CONFIG["noise"][k] for k in roman.NOISE_LEVELS]
    assert probs == sorted(probs) and 0 < probs[0] and probs[-1] <= 1


def test_config_models_revisions_and_outputs():
    for model in CONFIG["models"]:
        assert model in SOURCE["models"]
    for spec in CONFIG["transliteration"].values():
        if isinstance(spec, dict):
            assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]), spec
    assert CONFIG["items"]["answerable"] == CONFIG["items"]["unanswerable"] == 150
    assert CONFIG["items"]["split"] == "test"
    for key in ("output_dir", "scores_dir", "data_dir"):
        assert "phase6" in CONFIG[key]
    gguf = CONFIG["engines"]["llamacpp"]["gguf"]
    assert gguf["file"].endswith(".gguf") and re.fullmatch(r"[0-9a-f]{40}", gguf["revision"])


def test_config_comparisons():
    comps = CONFIG["scoring"]["comparisons"]
    assert len(comps) == 4
    for a, b in comps:
        assert a in roman.CONDITIONS and b in roman.CONDITIONS and a != b


def test_qa_budget_fits_laptop_context():
    budget = SOURCE["budgets"]["qa"]
    assert budget["input"] + budget["output"] <= CONFIG["engines"]["llamacpp"]["n_ctx"]
