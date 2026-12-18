@echo off
setlocal
for %%I in ("%~dp0..\..") do set "PROJECT_ROOT=%%~fI"
set "PYTHON_EXE=%PROJECT_ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"
set "REPORT_DIR=%~dp0reports"
if not exist "%REPORT_DIR%" mkdir "%REPORT_DIR%"

echo [W16.10-D] Read-only Executor/source inventory
echo Project: "%PROJECT_ROOT%"
echo Python:  "%PYTHON_EXE%"
"%PYTHON_EXE%" "%~dp0w16_10_executor_source_inventory.py" --root "%PROJECT_ROOT%" --output-dir "%REPORT_DIR%"
set "RC=%ERRORLEVEL%"
echo.
echo Inventory exit code: %RC%
exit /b %RC%
