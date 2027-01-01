from scripts.run_rcw_pilot import score_answer


def test_score_answer_uses_final_numeric_result():
    assert score_answer("2*x+4=18; 2*x=14; x=7", "x = 7")
    assert not score_answer("2*x+4=18; 2*x=14; x=8", "x = 7")


def test_score_answer_rejects_output_without_numbers():
    assert not score_answer("I cannot solve this.", "x = 7")
