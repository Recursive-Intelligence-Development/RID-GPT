from rid_gpt import cli


def test_unified_cli_dispatches_chat_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "chat_main", lambda argv=None: calls.append(argv))
    cli.main(["chat", "--checkpoint", "model.json", "--max-results", "2"])
    assert calls == [["--checkpoint", "model.json", "--max-results", "2"]]


def test_unified_cli_dispatches_train_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "train_main", lambda argv=None: calls.append(argv))
    cli.main(["train", "--text", "corpus.txt", "--steps", "25"])
    assert calls == [["--text", "corpus.txt", "--steps", "25"]]


def test_unified_cli_dispatches_generate_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "generate_main", lambda argv=None: calls.append(argv))
    cli.main(["generate", "--checkpoint", "model.json", "--prompt", "Hello"])
    assert calls == [["--checkpoint", "model.json", "--prompt", "Hello"]]


def test_unified_cli_dispatches_evaluate_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "evaluate_main", lambda argv=None: calls.append(argv))
    cli.main(["evaluate", "--checkpoint", "model.json", "--text", "held-out.txt"])
    assert calls == [["--checkpoint", "model.json", "--text", "held-out.txt"]]


def test_unified_cli_help_lists_primary_commands(capsys):
    try:
        cli.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    output = capsys.readouterr().out
    for command in ("chat", "train", "generate", "evaluate"):
        assert command in output


def test_unified_cli_defaults_to_interactive_chat(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "chat_main", lambda argv=None: calls.append(argv))
    cli.main([])
    assert calls == [[]]


def test_console_script_names_are_registered():
    import tomllib
    from pathlib import Path

    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    scripts = project["scripts"]
    assert scripts["RIDGPT"] == "rid_gpt.cli:main"
    assert scripts["ridgpt"] == "rid_gpt.cli:main"
    assert scripts["rid-gpt"] == "rid_gpt.cli:main"
