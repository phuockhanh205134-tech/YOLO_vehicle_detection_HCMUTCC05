@echo off
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
)
python "test 2.py"
echo.
echo Press any key to close...
pause >nul
