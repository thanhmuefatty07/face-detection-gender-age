#!/usr/bin/env bash
# ==============================================================================
# CHRONOS-HybridNet V2 Flagship + SCRFD-10G Launcher (macOS / Linux, Torch-Free)
# ==============================================================================
set -u

SOURCE="${BASH_SOURCE[0]:-$0}"
while [ -L "$SOURCE" ]; do
    DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null 2>&1 && pwd)"
    TARGET="$(readlink "$SOURCE")"
    case "$TARGET" in
        /*) SOURCE="$TARGET" ;;
        *) SOURCE="$DIR/$TARGET" ;;
    esac
done
ROOT_DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null 2>&1 && pwd)"
cd "$ROOT_DIR" || exit 1

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONIOENCODING="utf-8"
export OPENCV_LOG_LEVEL="OFF"
export OPENCV_VIDEOIO_DEBUG="0"

echo "========================================================================"
echo "  CHRONOS-HybridNet V2 Flagship + SCRFD-10G (100% Torch-Free Runtime)"
echo "========================================================================"

PY_EXE=""
if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    if "$ROOT_DIR/.venv/bin/python" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
        PY_EXE="$ROOT_DIR/.venv/bin/python"
    fi
fi

if [ -z "$PY_EXE" ]; then
    for cand in python3.13 python3.12 python3.11 python3.10 python3; do
        if command -v "$cand" >/dev/null 2>&1; then
            resolved="$(command -v "$cand")"
            if "$resolved" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
                PY_EXE="$resolved"
                break
            fi
        fi
    done
fi

if [ -z "$PY_EXE" ]; then
    echo "[ERROR] Python 3.10+ is required." >&2
    exit 1
fi

echo "[1/3] Python Runtime: $PY_EXE"

if ! "$PY_EXE" -c "import onnxruntime, cv2, numpy" >/dev/null 2>&1; then
    if [ "$PY_EXE" != "$ROOT_DIR/.venv/bin/python" ]; then
        echo "[2/3] Creating local virtual environment (.venv) for PEP 668 safety..."
        if [ -e "$ROOT_DIR/.venv" ]; then
            "$PY_EXE" -m venv --clear "$ROOT_DIR/.venv" || exit 1
        else
            "$PY_EXE" -m venv "$ROOT_DIR/.venv" || exit 1
        fi
        PY_EXE="$ROOT_DIR/.venv/bin/python"
    fi
    echo "[2/3] Installing minimal Torch-free dependencies into $PY_EXE..."
    "$PY_EXE" -m pip install --upgrade pip >/dev/null 2>&1 || true
    "$PY_EXE" -m pip install -r "$ROOT_DIR/requirements.txt" || exit 1
else
    echo "[2/3] Torch-free runtime dependencies verified."
fi

echo "[3/3] Verifying SHA-256 checksums of local production models..."
if ! "$PY_EXE" "$ROOT_DIR/fetch_models.py" --verify-only; then
    echo "" >&2
    echo "[ERROR] Missing or unverified models in models/." >&2
    echo "        Run 'python fetch_models.py' first to download and SHA-256-verify all weights." >&2
    exit 1
fi

exec "$PY_EXE" "$ROOT_DIR/run_client.py" --show-fps ${1+"$@"}
