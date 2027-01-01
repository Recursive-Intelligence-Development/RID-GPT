import json

import pytest

from scripts.build_rcw_pilot import compile_corpora, build_heldout
from scripts.run_rcw_pilot import score_answer, validate_dataset


def test_score_answer_uses_first_numeric_answer_not_worked_values():
    assert score_answer("7|W:2+5=7", "7")
    assert not score_answer("8|W:2+5=7", "7")


def test_score_answer_rejects_output_without_numbers():
    assert not score_answer("I cannot solve this.", "7")


def test_dataset_validator_checks_all_hashes(tmp_path):
    corpora, manifest = compile_corpora(training_count=6, ordering_seed=3)
    heldout = build_heldout(2)
    heldout_payload = {"format": "rid-gpt-rcw-heldout-v1", "prompts": heldout}
    import hashlib
    manifest["heldout_sha256"] = hashlib.sha256(
        json.dumps(heldout, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    for name, text in corpora.items():
        (tmp_path / f"{name}.txt").write_text(text, encoding="utf-8")

    validated, prompts = validate_dataset(tmp_path, manifest, heldout_payload)
    assert set(validated) == {"random", "easy_to_hard", "rcw_weave"}
    assert len(prompts) == 6

    (tmp_path / "rcw_weave.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        validate_dataset(tmp_path, manifest, heldout_payload)



def test_extract_seen_prompts_recovers_training_answers():
    from scripts.run_rcw_pilot import extract_seen_prompts

    corpus = (
        "CAP=arith|Q:2*3+1|A:7|W:2*3=6;6+1=7|ID=arith-000"
        "\\n\\n---\\n\\n"
        "CAP=algebra|Q:(2x+4)/2=8|A:x=6|W:*2:2x+4=16|ID=algebra-000"
    )
    prompts = extract_seen_prompts(corpus)
    assert len(prompts) == 2
    assert prompts[0]["prompt"] == "CAP=arith|Q:2*3+1|A:"
    assert prompts[0]["expected_answer"] == "7"
    assert prompts[1]["capability"] == "fractional-linear-equations"
    assert prompts[1]["expected_answer"] == "x=6"
