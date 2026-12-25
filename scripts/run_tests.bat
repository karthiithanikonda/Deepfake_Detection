@echo off
setlocal
rem Runs the automated tests and saves the result in test_results.txt. The app itself can stay open.
pushd "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found. Follow step 2 in README.md first.
    pause
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -c "import pypdf, pytest, httpx" 2>nul || ".venv\Scripts\python.exe" -m pip install pytest==8.3.5 httpx==0.28.1 pypdf==5.4.0
echo The tests are running. This can take a few minutes.
".venv\Scripts\python.exe" -m pytest > test_results.txt 2>&1
if errorlevel 1 (
    echo Some tests failed. The details are in test_results.txt.
) else (
    echo All tests passed. The details are in test_results.txt.
)
pause
popd
endlocal
