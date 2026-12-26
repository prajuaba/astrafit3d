@echo off
title AstraFit 3D - Local RGB-D Bike Fitting Studio
cd /d "%~dp0"

if not exist ".venv\Scripts\uvicorn.exe" (
    echo [ERROR] Virtual environment not found. Please run:
    echo   py -3.11 -m venv .venv
    echo   .\.venv\Scripts\Activate.ps1
    echo   pip install -r requirements.txt openni mediapipe
    pause
    exit /b 1
)

echo Starting AstraFit 3D on http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000
pause
