from collections import Counter

from scripts.build_rcw_pilot import build_blocks, build_heldout, compile_corpora


def test_three_corpora_have_identical_block_multisets_and_byte_counts():
    corpora, manifest = compile_corpora(training_count=12, ordering_seed=91)
    assert len(set(manifest["byte_counts"].values())) == 1
    assert set(corpora) == {"random", "easy_to_hard", "rcw_weave"}

    blocks, _ = build_blocks(12)
    expected = Counter(item["text"] for item in blocks)
    for corpus in corpora.values():
        actual = Counter(part for part in corpus.strip().split("\\n\\n---\\n\\n"))
        assert actual == expected


def test_rcw_places_each_prerequisite_pair_before_its_algebra_target():
    corpora, _ = compile_corpora(training_count=8, ordering_seed=4)
    blocks = corpora["rcw_weave"].strip().split("\\n\\n---\\n\\n")
    ids = [next(line.split("=", 1)[1].split("|", 1)[0] for line in block.splitlines()
                if line.startswith("ID=")) for block in blocks]
    for index in range(0, len(ids), 3):
        assert ids[index].startswith("arith-")
        assert ids[index + 1].startswith("fraction-")
        assert ids[index + 2].startswith("algebra-")


def test_heldout_suite_covers_all_three_capabilities_without_training_prompt_overlap():
    blocks, _ = build_blocks(24)
    training_text = "\\n".join(item["text"] for item in blocks)
    heldout = build_heldout(18)
    counts = Counter(item["capability"] for item in heldout)
    assert counts == {
        "arithmetic": 18,
        "fraction-operations": 18,
        "fractional-linear-equations": 18,
    }
    for item in heldout:
        assert item["prompt"].split("\\n", 1)[0] not in training_text
        assert item["expected_answer"]
