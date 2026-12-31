# Installing RID-GPT

RID-GPT is distributed as a command-line application. The installers create a
dedicated per-user Python virtual environment; they do not modify the system
Python installation.

> Public installation is enabled only after the first approved RID-GPT package
> release. The package and installer scripts must pass the clean-install
> qualification workflow before release.

## Requirements

- Python 3.10–3.14
- Linux or macOS on x86_64 or ARM64, or Windows on x64 or ARM64
- Internet access for the initial package installation

## Linux and macOS

Download the installer, inspect it, and run it:

```bash
curl -fsSLO https://github.com/Recursive-Intelligence-Development/RID-GPT/releases/latest/download/install.sh
less install.sh
sh install.sh
```

The installer supports Arch Linux and other mainstream Linux distributions
that provide Python with `venv`/ensurepip, as well as macOS. If virtual
environment creation fails on Linux, install the distribution's Python venv
package and retry. It installs the environment under
`~/.local/share/rid-gpt/venv`, creates command links in `~/.local/bin`, and
adds that directory to the startup file selected for the detected shell: `~/.bashrc` for Bash, `~/.zprofile` for zsh, or `~/.profile` for other shells.

Restart the terminal if the command is not available immediately.

## Windows PowerShell

Download and inspect the installer before running it:

```powershell
Invoke-WebRequest -Uri "https://github.com/Recursive-Intelligence-Development/RID-GPT/releases/latest/download/install.ps1" -OutFile "install.ps1"
Get-Content .\install.ps1
.\install.ps1
```

The Windows installer creates an isolated environment under
`%LOCALAPPDATA%\RID-GPT\venv` and adds its Scripts directory to the user's
PATH. Restart the terminal after installation.

## Launching RID-GPT

```bash
RIDGPT
```

The equivalent lowercase and hyphenated launchers are `ridgpt` and
`rid-gpt`. All three start interactive chat when no subcommand is supplied.
The explicit form is:

```bash
RIDGPT chat
```

Other operations remain available:

```bash
RIDGPT train --help
RIDGPT generate --help
RIDGPT evaluate --help
RIDGPT --version
```

## First launch and model setup

RID-GPT does not bundle pretrained weights. On launch, it checks these local
checkpoint paths:

- `checkpoints/rid-gpt.inference.json`
- `checkpoints/rid-gpt.json`

If no checkpoint is found, it explains how to train a model. After training,
start chat with the generated inference checkpoint:

```bash
RIDGPT train --text data/train.txt --steps 500
RIDGPT chat --checkpoint checkpoints/rid-gpt.inference.json
```

The current chat bootstrap uses Tavily for web-backed answers and therefore
requires a `TAVILY_API_KEY` environment variable. A standalone local
model-only chat mode is not yet available. RID-GPT does not silently download
model weights during first-run setup.

## Updating

After an approved release, update with:

```bash
python -m pip install --upgrade rid-gpt
```

The installer-managed environment can also be updated by rerunning the
installer. Existing checkpoints and training runs are stored outside the
package environment and are not removed by package upgrades.

## Uninstalling

Remove the isolated environment and command links manually.

Linux/macOS:

```bash
rm -rf "${XDG_DATA_HOME:-$HOME/.local/share}/rid-gpt"
rm -f "$HOME/.local/bin/RIDGPT" "$HOME/.local/bin/ridgpt" "$HOME/.local/bin/rid-gpt"
```

Windows PowerShell:

```powershell
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\RID-GPT"
```

Remove the RID-GPT Scripts directory from the user PATH if you no longer need
it.
