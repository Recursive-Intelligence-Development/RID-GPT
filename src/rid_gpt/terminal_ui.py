"""RID-GPT's lightweight, dependency-free terminal presentation."""
from __future__ import annotations
import os
import sys

BANNER = r"""
 ____  ___ ____        ____ ____ _____
|  _ \/ _ \  _ \      / ___|  _ \_   _|
| |_) | | | | | |_____| |  _| |_) || |
|  _ <| |_| | | |_____| |_| |  __/ | |
|_| \_\___/|_|_|      \____|_|    |_|
"""

class TerminalUI:
    """Small ANSI-aware terminal UI that remains readable without colour."""
    def __init__(self, *, stream=None, color: bool | None = None):
        self.stream = stream or sys.stdout
        if color is None:
            color = (hasattr(self.stream, "isatty") and self.stream.isatty()
                     and "NO_COLOR" not in os.environ
                     and os.environ.get("TERM", "") != "dumb")
        self.color = bool(color)

    def paint(self, value: str, code: str) -> str:
        return f"\033[{code}m{value}\033[0m" if self.color else value

    def line(self, value: str = "") -> None:
        print(value, file=self.stream)

    def banner(self) -> None:
        self.line(self.paint(BANNER.rstrip("\n"), "38;5;45"))
        self.line(self.paint("  LEARN  •  IMPROVE  •  EVOLVE", "1;38;5;214"))
        self.line(self.paint("  RID MODEL DEVELOPMENT FRAMEWORK", "38;5;245"))

    def panel(self, heading: str, lines: list[str], *, width: int = 58) -> None:
        width = max(32, min(width, 76))
        self.line(self.paint("  ┌─ " + heading + " " + "─" * max(0, width - len(heading) - 5) + "┐", "38;5;39"))
        for value in lines:
            value = value[:width - 4]
            self.line(self.paint("  │ ", "38;5;39") + value + " " * max(0, width - len(value) - 2) + self.paint("│", "38;5;39"))
        self.line(self.paint("  └" + "─" * (width + 1) + "┘", "38;5;39"))

    def prompt(self) -> str:
        return self.paint("  ridgpt", "1;38;5;45") + self.paint(" ❯ ", "1;38;5;214")
