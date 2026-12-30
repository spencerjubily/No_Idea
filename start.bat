@echo off
rem Starts the whole program: interview page, idea check, patent search and knowledge base.
rem The first time, it also installs what is needed.
title No Idea
cd /d "%~dp0"
set "PAGE=http://127.0.0.1:8000"
set "PY=.venv\Scripts\python.exe"

rem Already running? Then only open the page.
curl -s -f -m 3 -o nul %PAGE%/stats
if not errorlevel 1 (
    echo No Idea is already running. Opening the page...
    if not defined NO_BROWSER start "" %PAGE%
    exit /b 0
)

if not exist "%PY%" (
    echo Setting up Python for the first time...
    py -m venv .venv || python -m venv .venv
)
if not exist "%PY%" (
    echo Python was not found. Install it from https://www.python.org/downloads/ and try again.
    goto failed
)

"%PY%" -c "import sys; from importlib.util import find_spec as f; sys.exit(not all(map(f, 'requests trafilatura ddgs langchain_nvidia_ai_endpoints dotenv bs4 numpy fastembed fastapi uvicorn'.split())))"
if errorlevel 1 (
    echo Installing packages. This takes a few minutes, only the first time...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)

if not exist ".env" (
    copy .env.example .env >nul
    echo Put your NVIDIA_API_KEY in the file that opens now, save it, and start this again.
    start "" notepad .env
    goto failed
)

echo Starting No Idea. The page opens by itself when it is ready.
echo Keep this window open. Press Ctrl+C here to stop.
echo.
rem Waits in the background, at most two minutes, until the server answers.
if not defined NO_BROWSER start "" /b powershell -NoProfile -Command "foreach ($i in 1..120) { try { $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 %PAGE%/stats; Start-Process %PAGE%; break } catch { Start-Sleep 1 } }"
"%PY%" api.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo No Idea is not running. See the message above.
pause
exit /b 1
