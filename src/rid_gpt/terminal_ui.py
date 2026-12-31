"""RID-GPT's lightweight, dependency-free terminal presentation."""
from __future__ import annotations

import os
import sys

BANNER = r"""
 ____  ___ ____        ____ ____ _____
|  _ \/ _ \  _ \      / ___|  _ \_   _|
| |_) | | | | | |_____| |  _| |_) || |
|  _ <| |_| | | |_____| |_| |  __/ | |
|_| \\_\\___/|_|_|      \\____|_|    |_|
"""


class TerminalUI:
    """Small ANSI-aware terminal UI with a readable ASCII fallback."""

    def __init__(self, *, stream=None, color: bool | None = None):
        self.stream = stream or sys.stdout
        encoding = getattr(self.stream, "encoding", None) or "utf-8"
        try:
            "┌─┐│└─┘❯•".encode(encoding)
            self.unicode = True
        except (UnicodeEncodeError, LookupError):
            self.unicode = False
        if color is None:
            color = (
                hasattr(self.stream, "isatty")
                and self.stream.isatty()
                and "NO_COLOR" not in os.environ
                and os.environ.get("TERM", "") != "dumb"
            )
        self.color = bool(color)

    def paint(self, value: str, code: str) -> str:
        return f"\033[{code}m{value}\033[0m" if self.color else value

    def line(self, value: str = "") -> None:
        if not self.unicode:
            value = (value.replace("┌", "+").replace("┐", "+")
                     .replace("└", "+").replace("┘", "+")
                     .replace("─", "-").replace("│", "|")
                     .replace("❯", ">").replace("•", "|"))
        print(value, file=self.stream)

    def banner(self) -> None:
        self.line(self.paint(BANNER.rstrip("\n"), "38;5;45"))
        slogan = "  LEARN  •  IMPROVE  •  EVOLVE" if self.unicode else "  LEARN  |  IMPROVE  |  EVOLVE"
        self.line(self.paint(slogan, "1;38;5;214"))
        self.line(self.paint("  RID MODEL DEVELOPMENT FRAMEWORK", "38;5;245"))

    def panel(self, heading: str, lines: list[str], *, width: int = 58) -> None:
        width = max(32, min(width, 76))
        if self.unicode:
            top_left, top_right, bottom_left, bottom_right = "┌", "┐", "└", "┘"
            horizontal, vertical = "─", "│"
        else:
            top_left, top_right, bottom_left, bottom_right = "+", "+", "+", "+"
            horizontal, vertical = "-", "|"
        self.line(self.paint("  " + top_left + horizontal + " " + heading + " " + horizontal * max(0, width - len(heading) - 5) + top_right, "38;5;39"))
        for value in lines:
            value = value[:width - 4]
            self.line(self.paint("  " + vertical + " ", "38;5;39") + value + " " * max(0, width - len(value) - 2) + self.paint(vertical, "38;5;39"))
        self.line(self.paint("  " + bottom_left + horizontal * (width + 1) + bottom_right, "38;5;39"))

    def prompt(self) -> str:
        marker = " ❯ " if self.unicode else " > "
        return self.paint("  ridgpt", "1;38;5;45") + self.paint(marker, "1;38;5;214")
