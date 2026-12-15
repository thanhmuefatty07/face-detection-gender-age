@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul 2>&1
title CHRONOS-HybridNet V2 Flagship + SCRFD-10G (Torch-Free HUD)
cd /d "%~dp0"

echo ========================================================================
echo   CHRONOS-HybridNet V2 Flagship + SCRFD-10G (100%% Torch-Free Runtime)
echo ========================================================================

set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if !errorlevel! equ 0 set "PY_EXE=.venv\Scripts\python.exe"
)

if "%PY_EXE%"=="" (
    for %%P in (python py) do (
        if "!PY_EXE!"=="" (
            %%P -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
            if !errorlevel! equ 0 (
                for /f "delims=" %%X in ('%%P -c "import sys; print(sys.executable)" 2^>nul') do (
                    if "!PY_EXE!"=="" set "PY_EXE=%%X"
                )
            )
        )
    )
)

if "%PY_EXE%"=="" (
    echo [ERROR] Python 3.10+ is required. Install Python 3.11 from https://www.python.org/
    pause
    exit /b 1
)

echo [1/3] Python Runtime : "%PY_EXE%"

"%PY_EXE%" -c "import onnxruntime, cv2, numpy" >nul 2>&1
if %errorlevel% neq 0 (
    echo [2/3] Installing minimal Torch-free runtime dependencies from requirements.txt...
    "%PY_EXE%" -m pip install -r requirements.txt
    if !errorlevel! neq 0 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Torch-free runtime dependencies verified.
)

echo [3/3] Verifying SHA-256 checksums of local production models...
"%PY_EXE%" fetch_models.py --verify-only
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Missing or unverified models in models\.
    echo         Run 'python fetch_models.py' first to download and SHA-256-verify all weights.
    pause
    exit /b 1
)

echo.
"%PY_EXE%" run_client.py --show-fps %*
set "EXIT_CODE=%errorlevel%"
if %EXIT_CODE% neq 0 (
    echo.
    echo [WARN] Client exited with code %EXIT_CODE%.
    pause
)
endlocal & exit /b %EXIT_CODE%
