#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if command -v python3 >/dev/null 2>&1; then
    PY="python3"
elif command -v python >/dev/null 2>&1; then
    PY="python"
else
    echo "[Ошибка] Python 3 не найден. Установи python3 и повтори запуск."
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "Создаю отдельное окружение .venv..."
    "$PY" -m venv .venv
fi

RUN_PY=".venv/bin/python"
if ! "$RUN_PY" -c "import torch" >/dev/null 2>&1; then
    echo "Устанавливаю PyTorch..."
    "$RUN_PY" -m pip install --upgrade pip
    "$RUN_PY" -m pip install -r requirements.txt
fi

exec "$RUN_PY" mabmite_1b.py