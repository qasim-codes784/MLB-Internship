@echo off
REM One-click launcher: creates .venv (first run only), installs deps, opens the Streamlit app.
cd /d "%~dp0"

set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=py -3.12"

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating virtual environment...
    %PY% -m venv .venv || (echo Python 3.12 not found. Install it from python.org & pause & exit /b 1)
)

echo [setup] Installing requirements...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q || (echo pip install failed & pause & exit /b 1)

echo [run] Starting app at http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run toolkit\streamlit_app.py
pause
