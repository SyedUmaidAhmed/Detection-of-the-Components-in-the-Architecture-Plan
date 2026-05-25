#!/usr/bin/env bash
# Launch the Symbol Matcher UI.
#
#   1. cd into symbol_matcher/
#   2. source .venv/bin/activate
#   3. (optional) Put ANTHROPIC_API_KEY into ../.env or the current shell to
#      enable the Claude Vision verifier.
#   4. bash run_ui.sh
#
# Opens http://localhost:8501.

set -euo pipefail
cd "$(dirname "$0")"

# Load ../.env or .env into this shell so the warning below reflects reality
# (python-dotenv would load it anyway inside Python, but the bash check below
# doesn't see Python's env). Only matches simple KEY=VALUE lines, ignores
# comments and blanks.
for envfile in "../.env" ".env"; do
    if [ -f "$envfile" ]; then
        # shellcheck disable=SC2046
        set -a
        # Filter to KEY=value form; skip comments/blanks
        eval "$(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' "$envfile" | grep -v '^#')"
        set +a
        echo "[note] loaded env from $envfile"
    fi
done

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo "[note] ANTHROPIC_API_KEY not set. Claude Vision verifier will fail if used."
    echo "       Set it in your shell or put it in ../.env to enable."
else
    echo "[note] ANTHROPIC_API_KEY detected (Claude Vision verifier enabled)."
fi

exec streamlit run symbol_matcher/ui.py "$@"
