import json

import pytest

from rid_gpt.recursive_training import (
    build_recursive_corpus,
    load_reviewed_corrections,
    sha256_file,
    validate_parent_acceptance,
)


def correction_file(path, approved=True):
    payload = {
        "format": "rid-gpt-recursive-corrections-v1",
        "corrections": [{
            "id": "math-001",
            "topic": "fractions",
            "prompt": "Simplify 6/8.",
            "target": "6/8 simplifies to 3/4 after dividing numerator and denominator by 2.",
            "evidence": "The numerator and denominator share the common factor 2.",
            "reviewed_by": "reviewer-a",
            "approved": approved,
        }],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def score(sample_index, candidate=4, parent=4, critical=False):
    return {
        "sample_index": sample_index,
        "candidate": {
            "relevance": candidate,
            "readability": candidate,
            "coherence": candidate,
            "task_fulfilment": candidate,
            "critical_failure": critical,
        },
        "parent": {
            "relevance": parent,
            "readability": parent,
            "coherence": parent,
            "task_fulfilment": parent,
            "critical_failure": False,
        },
    }


def valid_review(checkpoint, *, target_candidate=4.5, target_parent=4, anchor_candidate=4, anchor_parent=4.5):
    samples = [
        {"prompt": "Targeted question", "track": "targeted", "parent_output": "parent"},
        {"prompt": "Stable anchor", "track": "anchor", "parent_output": "parent"},
    ]
    return {
        "format": "rid-gpt-recursive-review-v1",
        "decision": "accept",
        "candidate_checkpoint_sha256": sha256_file(checkpoint),
        "samples": samples,
        "reviewers": [
            {
                "reviewer_id": reviewer_id,
                "ratings": [
                    score(0, target_candidate, target_parent),
                    score(1, anchor_candidate, anchor_parent),
                ],
            }
            for reviewer_id in ("reviewer-a", "reviewer-b")
        ],
    }


def test_recursive_corpus_contains_base_and_verified_corrections():
    correction = {
        "id": "math-001",
        "topic": "fractions",
        "prompt": "Simplify 6/8.",
        "target": "6/8 = 3/4.",
        "evidence": "Divide numerator and denominator by 2.",
        "reviewed_by": "reviewer-a",
    }
    first, manifest = build_recursive_corpus(
        "Base fact one.\nBase fact two.\n",
        [correction],
        seed=19,
        correction_repeats=2,
    )
    second, _ = build_recursive_corpus(
        "Base fact one.\nBase fact two.\n",
        [correction],
        seed=19,
        correction_repeats=2,
    )
    assert first == second
    assert "Base fact one." in first
    assert "### Verified response:" in first
    assert manifest["approved_correction_count"] == 1
    assert manifest["correction_record_count_in_training_mix"] == 2
    assert len(first.split("### Instruction:")) == 3


def test_corrections_require_approval_evidence_and_reviewer(tmp_path):
    path = tmp_path / "corrections.json"
    correction_file(path, approved=False)
    with pytest.raises(ValueError, match="no approved examples"):
        load_reviewed_corrections(path, ["Explain gravity."])

    correction_file(path, approved=True)
    loaded = load_reviewed_corrections(path, ["Explain gravity."])
    assert loaded[0]["id"] == "math-001"


def test_correction_cannot_leak_fixed_held_out_prompt(tmp_path):
    path = tmp_path / "corrections.json"
    correction_file(path, approved=True)
    with pytest.raises(ValueError, match="held-out evaluation prompt"):
        load_reviewed_corrections(path, ["  Simplify 6/8. "])


def test_parent_acceptance_requires_hash_two_reviewers_and_improvement(tmp_path):
    checkpoint = tmp_path / "candidate.json"
    checkpoint.write_text('{"checkpoint":"example"}', encoding="utf-8")
    review = valid_review(checkpoint)
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review), encoding="utf-8")
    assert validate_parent_acceptance(path, checkpoint)["decision"] == "accept"

    review["candidate_checkpoint_sha256"] = "0" * 64
    path.write_text(json.dumps(review), encoding="utf-8")
    with pytest.raises(ValueError, match="hash does not match"):
        validate_parent_acceptance(path, checkpoint)


def test_parent_acceptance_rejects_target_regression_and_anchor_regression(tmp_path):
    checkpoint = tmp_path / "candidate.json"
    checkpoint.write_text("candidate", encoding="utf-8")
    path = tmp_path / "review.json"

    review = valid_review(checkpoint, target_candidate=4, target_parent=4.5)
    path.write_text(json.dumps(review), encoding="utf-8")
    with pytest.raises(ValueError, match="did not improve the targeted"):
        validate_parent_acceptance(path, checkpoint)

    review = valid_review(checkpoint, anchor_candidate=4.0, anchor_parent=5.0)
    path.write_text(json.dumps(review), encoding="utf-8")
    with pytest.raises(ValueError, match="regresses"):
        validate_parent_acceptance(path, checkpoint)


def test_parent_acceptance_rejects_critical_failure(tmp_path):
    checkpoint = tmp_path / "candidate.json"
    checkpoint.write_text("candidate", encoding="utf-8")
    path = tmp_path / "review.json"
    review = valid_review(checkpoint)
    review["reviewers"][1]["ratings"][0]["candidate"]["critical_failure"] = True
    path.write_text(json.dumps(review), encoding="utf-8")
    with pytest.raises(ValueError, match="critical failure"):
        validate_parent_acceptance(path, checkpoint)
