import pytest

from rid_gpt.rid_cli import GRAPH_FORMAT, compile_capability_graph


def graph():
    return {
        "format": GRAPH_FORMAT,
        "capabilities": [
            {
                "id": "arithmetic",
                "name": "Arithmetic",
                "depends_on": [],
                "examples": [{
                    "prompt": "What is 2 + 3?",
                    "target": "5",
                    "evidence": "Direct addition.",
                }],
            },
            {
                "id": "fractions",
                "name": "Fractions",
                "depends_on": ["arithmetic"],
                "examples": [{
                    "prompt": "Simplify 6/8.",
                    "target": "3/4",
                    "evidence": "Divide numerator and denominator by 2.",
                }],
            },
            {
                "id": "algebra",
                "name": "Algebra",
                "depends_on": ["arithmetic", "fractions"],
                "examples": [{
                    "prompt": "Solve x/2 = 3.",
                    "target": "x = 6",
                    "evidence": "Multiply both sides by 2.",
                }],
            },
        ],
    }


def test_recursive_weave_expands_prerequisite_closure_in_order():
    corpus, manifest = compile_capability_graph(graph(), max_depth=2)
    assert "Arithmetic" in corpus
    assert "Fractions" in corpus
    assert "Algebra" in corpus
    algebra = next(item for item in manifest["included_records"] if item["capability_id"] == "algebra")
    assert algebra["dependency_closure"] == ["arithmetic", "fractions"]
    assert algebra["depth"] == 2
    assert manifest["included_record_count"] == 3


def test_depth_limits_capability_expansion():
    corpus, manifest = compile_capability_graph(graph(), max_depth=1)
    assert "Algebra" not in corpus
    assert manifest["included_record_count"] == 2


def test_rejects_dependency_cycles():
    payload = graph()
    payload["capabilities"][0]["depends_on"] = ["algebra"]
    with pytest.raises(ValueError, match="cycle"):
        compile_capability_graph(payload, max_depth=3)


def test_rejects_unknown_dependencies():
    payload = graph()
    payload["capabilities"][1]["depends_on"] = ["missing"]
    with pytest.raises(ValueError, match="unknown dependencies"):
        compile_capability_graph(payload, max_depth=3)


def test_requires_evidence_backed_examples():
    payload = graph()
    payload["capabilities"][0]["examples"][0]["evidence"] = ""
    with pytest.raises(ValueError, match="prompt, target and evidence"):
        compile_capability_graph(payload, max_depth=2)


def test_deterministic_compilation():
    first, first_manifest = compile_capability_graph(graph(), max_depth=2)
    second, second_manifest = compile_capability_graph(graph(), max_depth=2)
    assert first == second
    assert first_manifest["corpus_sha256"] == second_manifest["corpus_sha256"]
