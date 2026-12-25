@echo off
setlocal
rem Connects the app to PostgreSQL. Optional: setup_database.bat 5433 uses another port.
pushd "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found. Follow step 2 in README.md first.
    pause
    popd
    exit /b 1
)
set "PORT=%~1"
if "%PORT%"=="" set "PORT=5432"
".venv\Scripts\python.exe" scripts\setup_database.py --port %PORT%
pause
popd
endlocal
