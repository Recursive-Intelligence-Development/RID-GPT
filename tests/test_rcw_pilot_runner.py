from scripts.run_rcw_pilot import score_answer


def test_score_answer_matches_direct_numeric_completion():
    assert score_answer("7", "7")
    assert not score_answer("8", "7")


def test_score_answer_rejects_output_without_numbers():
    assert not score_answer("I cannot solve this.", "7")
