@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul 2>&1
title CHRONOS-HybridNet V2 Flagship + SCRFD-10G (Torch-Free HUD)
cd /d "%~dp0"

echo ========================================================================
echo   CHRONOS-HybridNet V2 Flagship + SCRFD-10G (100%% Torch-Free Runtime)
echo ========================================================================

set "PY_EXE="
if exist ".venv\Scripts\python.exe" call :probe_python ".venv\Scripts\python.exe"
if not defined PY_EXE call :probe_python py -3.12
if not defined PY_EXE call :probe_python py -3.11
if not defined PY_EXE call :probe_python python
if not defined PY_EXE call :probe_python py

if not defined PY_EXE (
    echo [ERROR] Python 3.10+ is required. Install Python 3.11 from https://www.python.org/
    pause
    exit /b 1
)

echo [1/3] Python Runtime : "%PY_EXE%"

"%PY_EXE%" -c "import sys, onnxruntime, cv2, numpy; (sys.version_info >= (3, 14)) or __import__('openvino')" >nul 2>&1
if errorlevel 1 (
    echo [2/3] Installing minimal Torch-free runtime dependencies from requirements.txt...
    "%PY_EXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Torch-free runtime dependencies verified.
)

echo [3/3] Verifying SHA-256 checksums of local production models...
"%PY_EXE%" fetch_models.py --verify-only
if errorlevel 1 (
    echo.
    echo [ERROR] Missing or unverified models in models\.
    echo         Run 'python fetch_models.py' first to download and SHA-256-verify all weights.
    pause
    exit /b 1
)

echo.
"%PY_EXE%" run_client.py --show-fps %*
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [WARN] Client exited with code %EXIT_CODE%.
    pause
)
endlocal & exit /b %EXIT_CODE%

:probe_python
if defined PY_EXE exit /b 0
%* -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 exit /b 1
for /f "usebackq delims=" %%X in (`call %* -c "import sys; print(sys.executable)" 2^>nul`) do (
    if not defined PY_EXE set "PY_EXE=%%X"
)
exit /b 0
