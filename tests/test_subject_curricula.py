"""Regression tests for deterministic subject curricula."""
from scripts.build_subject_corpus import logic_records, mathematics_records


def test_mathematics_curriculum_covers_requested_domains():
    text = "\n".join(mathematics_records()).lower()
    for concept in (
        "arithmetic", "fraction", "percentage", "algebra", "geometry",
        "trigonometry", "calculus", "probability", "statistics", "proof",
    ):
        assert concept in text


def test_logic_curriculum_covers_requested_domains():
    text = "\n".join(logic_records()).lower()
    for concept in (
        "truth table", "deduction", "induction", "causation", "fallacy",
        "uncertainty", "multi-step", "modus tollens", "contradiction",
    ):
        assert concept in text


def test_curricula_include_checkable_examples():
    mathematics = "\n".join(mathematics_records())
    logic = "\n".join(logic_records())
    assert "17 + 24 = 41" in mathematics
    assert "3x = 3" in mathematics
    assert "Modus ponens" in logic
    assert "Affirming the consequent is invalid" in logic
