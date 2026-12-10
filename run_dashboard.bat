@echo off
cd /d "%~dp0"
echo Starting PhishShield Dashboard...
echo Open http://127.0.0.1:5050 in your browser.
echo Press Ctrl+C to stop the server.
echo.
"C:\Program Files\Python314\python.exe" app.py
if errorlevel 1 (
    echo.
    echo Trying default python command...
    python app.py
)
pause
