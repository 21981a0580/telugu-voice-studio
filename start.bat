@echo off
title Telugu Voice Studio
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo.
echo  ==================================================
echo   Telugu Voice Studio - Local Voice Model Web App
echo  ==================================================
echo   Open in browser: http://127.0.0.1:8000
echo   Press Ctrl+C to stop the server.
echo  ==================================================
echo.

start "" "http://127.0.0.1:8000"
"%PYTHON_EXE%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
