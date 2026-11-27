#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=================================================="
echo "  clipping.in - One-Click Studio Launcher"
echo "=================================================="

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Creating virtual environment..."
  python3 -m venv .venv
  echo "[2/3] Installing dependencies..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

echo "[3/3] Starting clipping.in at http://127.0.0.1:8000 (Admin: /admin)"
(sleep 3 && (command -v xdg-open >/dev/null && xdg-open http://127.0.0.1:8000 || command -v open >/dev/null && open http://127.0.0.1:8000 || true)) &
exec .venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"
