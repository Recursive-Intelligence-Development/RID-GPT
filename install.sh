#!/bin/sh
# Install RID-GPT into a dedicated per-user virtual environment.
set -eu

PACKAGE_SPEC=${RIDGPT_PACKAGE_SPEC:-rid-gpt}
DATA_HOME=${XDG_DATA_HOME:-"$HOME/.local/share"}
INSTALL_ROOT="$DATA_HOME/rid-gpt"
VENV="$INSTALL_ROOT/venv"
BIN_DIR="$HOME/.local/bin"

fail() {
  printf 'RID-GPT installer: %s\n' "$*" >&2
  exit 1
}

case "$(uname -s)" in
  Linux|Darwin) OS="$(uname -s)" ;;
  *) fail "unsupported operating system: $(uname -s). Use install.ps1 on Windows." ;;
esac

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64|aarch64|arm64) ;;
  *) fail "unsupported CPU architecture: $ARCH (supported: x86_64 and ARM64)" ;;
esac

PYTHON=""
for candidate in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 14) else 1)' >/dev/null 2>&1; then
      PYTHON="$candidate"
      break
    fi
  fi
done
[ -n "$PYTHON" ] || fail "Python 3.10–3.14 is required. Install a supported Python version and run this installer again."

printf 'Installing RID-GPT for %s/%s using %s\n' "$OS" "$ARCH" "$PYTHON"
# Never replace an unrelated command already present in the user's bin directory.
for command_name in RIDGPT ridgpt rid-gpt; do
  link="$BIN_DIR/$command_name"
  target="$VENV/bin/$command_name"
  if [ -e "$link" ] || [ -L "$link" ]; then
    if [ ! -L "$link" ] || [ "$(readlink "$link")" != "$target" ]; then
      fail "refusing to replace existing path: $link (move it aside and retry)"
    fi
  fi
done
mkdir -p "$INSTALL_ROOT" "$BIN_DIR"

if [ ! -x "$VENV/bin/python" ]; then
  rm -rf "$VENV"
  "$PYTHON" -m venv "$VENV" || fail "could not create a virtual environment. Install your distribution's Python venv/ensurepip package and retry."
fi

"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install --upgrade "$PACKAGE_SPEC"

for command_name in RIDGPT ridgpt rid-gpt; do
  [ -x "$VENV/bin/$command_name" ] || fail "installed package did not provide the $command_name command"
  ln -sfn "$VENV/bin/$command_name" "$BIN_DIR/$command_name"
done

# Update only the active user's likely interactive startup file. Never touch
# multiple shells' profiles or create unrelated startup files.
case "${SHELL##*/}" in
  zsh) STARTUP_FILE="$HOME/.zprofile" ;;
  bash) STARTUP_FILE="$HOME/.bashrc" ;;
  *) STARTUP_FILE="$HOME/.profile" ;;
esac
PATH_LINE='export PATH="$HOME/.local/bin:$PATH"'
if ! { [ -f "$STARTUP_FILE" ] && grep -Fq "$PATH_LINE" "$STARTUP_FILE"; }; then
  printf '\n# Added by RID-GPT installer\n%s\n' "$PATH_LINE" >> "$STARTUP_FILE"
fi

case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) export PATH="$BIN_DIR:$PATH" ;;
esac

printf '\nRID-GPT installation completed.\n'
printf 'Run: RIDGPT\n'
printf 'Updated PATH in: %s\n' "$STARTUP_FILE"
printf 'Restart your terminal if the command is not yet found in new shells.\n'
