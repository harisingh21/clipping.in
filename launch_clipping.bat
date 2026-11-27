@echo off
title clipping.in - One-Click 3D AI Studio & Android LAN Launcher
cd /d "%~dp0"

echo ==================================================
echo   clipping.in - One-Click Studio + Android LAN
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

for /f "delims=" %%I in ('.venv\Scripts\python.exe -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('10.255.255.255',1)); print(s.getsockname()[0]); s.close()" 2^>nul') do set "LAN_IP=%%I"

echo [3/3] Server listening on ALL network interfaces (port 8000):
echo       PC Studio URL:      http://127.0.0.1:8000/
echo       PC Admin URL:       http://127.0.0.1:8000/admin  (Key: clipping-admin-2026)
if defined LAN_IP (
    echo       Android Studio URL: http://%LAN_IP%:8000/
    echo       Android Admin URL:  http://%LAN_IP%:8000/admin
)
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"
.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
pause
