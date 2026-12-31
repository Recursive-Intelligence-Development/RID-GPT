#!/usr/bin/env bash
set -Eeuo pipefail

REPO="Recursive-Intelligence-Development/RID-GPT"
ASSET="rid_gpt-0.1.0.tar.gz"
INSTALL_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/rid-gpt"
BIN_DIR="${HOME}/.local/bin"
VENV="${INSTALL_ROOT}/venv"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() { printf 'RID-GPT installer: %s\n' "$*" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || fail "Python 3.10–3.14 is required. Install Python, then rerun this script."
PYTHON="$(command -v python3)"
"$PYTHON" - <<'PY' || exit 1
import sys
if not ((3, 10) <= sys.version_info[:2] <= (3, 14)):
    raise SystemExit("RID-GPT requires Python 3.10–3.14; found " + sys.version.split()[0])
PY
command -v curl >/dev/null 2>&1 || fail "curl is required."

RELEASE_BASE="${RID_GPT_RELEASE_BASE_URL:-https://github.com/$REPO/releases/latest/download}"
URL="$RELEASE_BASE/$ASSET"
printf 'Downloading RID-GPT package…\n'
curl --fail --location --silent --show-error "$URL" --output "$TMP_DIR/$ASSET" ||
  fail "Could not download $ASSET. Confirm that the latest GitHub Release includes this asset."
curl --fail --location --silent --show-error "$RELEASE_BASE/SHA256SUMS" --output "$TMP_DIR/SHA256SUMS" ||
  fail "Could not download SHA256SUMS from the release."
EXPECTED="$(awk '$2 == "rid_gpt-0.1.0.tar.gz" {print $1; exit}' "$TMP_DIR/SHA256SUMS")"
[[ "$EXPECTED" =~ ^[[:xdigit:]]{64}$ ]] || fail "Release checksum for $ASSET is missing or malformed."
ACTUAL="$(sha256sum "$TMP_DIR/$ASSET" | awk '{print $1}')"
[[ "$ACTUAL" == "$EXPECTED" ]] || fail "SHA-256 verification failed for $ASSET."

mkdir -p "$INSTALL_ROOT" "$BIN_DIR"
"$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install "$TMP_DIR/$ASSET"
cat > "$BIN_DIR/RIDGPT" <<EOF
#!/usr/bin/env bash
exec "$VENV/bin/rid-gpt-chat" "\$@"
EOF
chmod 755 "$BIN_DIR/RIDGPT"

case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) printf '\nAdd this directory to PATH if needed:\n  %s\n' "$BIN_DIR" ;;
esac
printf '\nRID-GPT installed. Start it with: RIDGPT\n'
printf 'If the command is not found, run: export PATH="$BIN_DIR:$PATH"\n'
