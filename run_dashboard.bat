@echo off
REM Double-click to install (first time) and launch the Pick of the Day dashboard on Windows.
cd /d "%~dp0"
set PY=python
where py >NUL 2>NUL && set PY=py
%PY% --version || (echo Python is not installed. Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH". & pause & exit /b 1)
if not exist .venv %PY% -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt || (echo Install failed - see the error above. & pause & exit /b 1)
echo.
echo Starting the dashboard. It opens in your browser at http://localhost:8501
echo Keep this window open while you use it; close it to stop the dashboard.
python -m streamlit run app.py --server.address 127.0.0.1
pause
