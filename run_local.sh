#!/usr/bin/env bash
# Privacy-First 1-command local launcher (macOS / Linux).
# Runs completely offline on 127.0.0.1 so research images never leave this machine.
set -euo pipefail

cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  .venv/bin/pip install --quiet pillow fastapi uvicorn python-multipart
fi

export STUDIO_MODE="${STUDIO_MODE:-local}"
echo "Starting Synthetic Image Studio in ${STUDIO_MODE^^} mode at http://127.0.0.1:8000"
exec .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
