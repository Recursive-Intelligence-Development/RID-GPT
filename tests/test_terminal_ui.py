from rid_gpt.terminal_ui import TerminalUI


def test_terminal_ui_renders_banner_panels_and_prompt_without_ansi(capsys):
    ui = TerminalUI(color=False)
    ui.banner()
    ui.panel("SESSION", ["Mode: web-backed bootstrap"])
    assert ui.prompt() == "  ridgpt ❯ "
    output = capsys.readouterr().out
    assert "LEARN  •  IMPROVE  •  EVOLVE" in output
    assert "SESSION" in output
    assert "\\033[" not in output


def test_chat_first_run_has_terminal_identity_and_exits_cleanly(monkeypatch, capsys):
    import builtins
    from rid_gpt import cli

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(builtins, "input", lambda _prompt: "/exit")
    cli.chat_main([])
    output = capsys.readouterr().out
    assert "RID MODEL DEVELOPMENT FRAMEWORK" in output
    assert "needs TAVILY_API_KEY" in output
    assert "No trained RID-GPT weights were found." in output
    assert "Goodbye." in output
