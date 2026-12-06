#!/usr/bin/env bash
# Chạy app mô phỏng PSO/WOA trên Linux / macOS / Git Bash:  ./run_app.sh
# Lần đầu: tự tạo môi trường ảo .venv và cài thư viện trong requirements.txt.
# Tham số thêm được chuyển cho streamlit, ví dụ: ./run_app.sh --server.port 8600
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8   # in được tiếng Việt / Unicode ra console

if [ -x .venv/Scripts/python.exe ]; then
    PY=.venv/Scripts/python.exe          # venv tạo trên Windows (Git Bash)
elif [ -x .venv/bin/python ]; then
    PY=.venv/bin/python
else
    echo "[1/2] Tạo môi trường ảo .venv ..."
    python3 -m venv .venv 2>/dev/null || python -m venv .venv
    if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python.exe; fi
fi

if ! "$PY" -c "import streamlit, scipy, pandas, matplotlib" >/dev/null 2>&1; then
    echo "[2/2] Cài thư viện từ requirements.txt ..."
    "$PY" -m pip install -r requirements.txt
fi

echo "Đang khởi động app, địa chỉ sẽ hiện bên dưới (Ctrl+C để dừng)"
exec "$PY" -m streamlit run app.py "$@"
