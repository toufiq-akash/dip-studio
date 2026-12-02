@echo off
REM One-click start for Windows: creates a virtual environment, installs packages, runs the site.
cd /d "%~dp0"
if not exist venv (
    py -3 -m venv venv || python -m venv venv
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Open http://127.0.0.1:5000 in your browser.  Press Ctrl+C to stop.
python run.py
pause
