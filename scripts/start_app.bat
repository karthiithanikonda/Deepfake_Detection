@echo off
setlocal
rem Starts the web page and the API. Optional: start_app.bat 8010 uses another port.
set "PROJECT_ROOT=%~dp0.."
pushd "%PROJECT_ROOT%"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found. Follow step 2 in README.md first.
    pause
    popd
    exit /b 1
)
where ffprobe >nul 2>nul
if errorlevel 1 (
    echo FFmpeg not found. Install it with: winget install Gyan.FFmpeg
    echo Then open a new terminal and start again.
    pause
    popd
    exit /b 1
)
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8001"
".venv\Scripts\python.exe" scripts\run_app.py %PORT%
if errorlevel 1 pause
popd
endlocal
