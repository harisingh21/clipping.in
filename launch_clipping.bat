@echo off
title clipping.in - One-Click 3D AI Studio Launcher
cd /d "%~dp0"

echo ==================================================
echo   clipping.in - One-Click Studio Launcher
echo ==================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python 3.10+ is required on PATH.
        pause
        exit /b 1
    )
    echo [2/3] Installing dependencies (first run takes a few minutes)...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt
) else (
    echo [1/2] Virtual environment ready.
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [Note] Global ffmpeg not found in PATH - checking local AppData fallback in app/config.py...
)

echo [3/3] Starting clipping.in server on http://127.0.0.1:8000 ...
echo       Admin Console: http://127.0.0.1:8000/admin  (Key: clipping-admin-2026)
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
