import builtins

from rid_gpt import cli


def test_first_run_without_key_supports_help_clear_and_exit(monkeypatch, capsys):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    answers = iter(["/help", "/clear", "/exit"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    cli.chat_main([])

    output = capsys.readouterr().out
    assert "FIRST RUN" in output
    assert "No trained RID-GPT weights were found." in output
    assert "needs TAVILY_API_KEY" in output
    assert "You can explore commands now; web questions need this key." in output
    assert "/help     show this command guide" in output
    assert "Conversation context cleared." in output
    assert "Goodbye." in output


def test_first_run_web_question_without_key_shows_setup_error_and_recovers(monkeypatch, capsys):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    answers = iter(["What is new today?", "/exit"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    cli.chat_main([])

    output = capsys.readouterr().out
    assert "TAVILY_API_KEY is not configured" in output
    assert "Traceback" not in output
    assert "Goodbye." in output


def test_first_run_eof_exits_cleanly_without_key(monkeypatch, capsys):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    def end_input(_prompt=""):
        raise EOFError

    monkeypatch.setattr(builtins, "input", end_input)
    cli.chat_main([])

    output = capsys.readouterr().out
    assert "needs TAVILY_API_KEY" in output
    assert "Goodbye." in output
