@echo off
setlocal EnableExtensions EnableDelayedExpansion
title RFS2 W16.10-D Executor Source Inventory
color 07

for %%I in ("%~dp0..\..") do set "PROJECT_ROOT=%%~fI"
set "SCRIPT_PATH=%~dp0w16_10_executor_source_inventory.py"
set "REPORT_DIR=%~dp0reports"
set "LOG_FILE=%REPORT_DIR%\executor_source_inventory_console.log"

echo ============================================================
echo  RFS2 W16.10-D - READ-ONLY EXECUTOR SOURCE INVENTORY
echo ============================================================
echo.
echo Project root: "%PROJECT_ROOT%"
echo Script:       "%SCRIPT_PATH%"
echo.

if not exist "%PROJECT_ROOT%\" (
    echo [ERROR] Project root not found.
    goto :finish_error
)

if not exist "%SCRIPT_PATH%" (
    echo [ERROR] Python inventory script not found.
    echo Expected: "%SCRIPT_PATH%"
    goto :finish_error
)

if not exist "%REPORT_DIR%\" mkdir "%REPORT_DIR%"
if not exist "%REPORT_DIR%\" (
    echo [ERROR] Cannot create report directory.
    goto :finish_error
)

rem Prefer project-local venv, then the known W16 venv, then PATH.
set "PYTHON_EXE="
if exist "%PROJECT_ROOT%\.venv\Scripts\python.exe" set "PYTHON_EXE=%PROJECT_ROOT%\.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe" set "PYTHON_EXE=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"

if defined PYTHON_EXE (
    echo Python: "%PYTHON_EXE%"
    "%PYTHON_EXE%" --version
    echo.
    "%PYTHON_EXE%" "%SCRIPT_PATH%" --root "%PROJECT_ROOT%" --output-dir "%REPORT_DIR%" > "%LOG_FILE%" 2>&1
    set "RC=!ERRORLEVEL!"
) else (
    where python >nul 2>nul
    if not errorlevel 1 (
        echo Python: python from PATH
        python --version
        echo.
        python "%SCRIPT_PATH%" --root "%PROJECT_ROOT%" --output-dir "%REPORT_DIR%" > "%LOG_FILE%" 2>&1
        set "RC=!ERRORLEVEL!"
    ) else (
        where py >nul 2>nul
        if not errorlevel 1 (
            echo Python: py -3 launcher
            py -3 --version
            echo.
            py -3 "%SCRIPT_PATH%" --root "%PROJECT_ROOT%" --output-dir "%REPORT_DIR%" > "%LOG_FILE%" 2>&1
            set "RC=!ERRORLEVEL!"
        ) else (
            echo [ERROR] Python was not found.
            echo Check the W16 virtual environment path or install Python 3.
            goto :finish_error
        )
    )
)

echo ============================================================
echo  PYTHON OUTPUT
echo ============================================================
if exist "%LOG_FILE%" (
    type "%LOG_FILE%"
) else (
    echo [ERROR] Python output log was not created.
)

echo.
echo ============================================================
echo Exit code: %RC%
echo Console log: "%LOG_FILE%"
echo JSON reports: "%REPORT_DIR%"
echo ============================================================
if not "%RC%"=="0" (
    echo.
    echo [FAILED] Inventory did not complete successfully.
) else (
    echo.
    echo [OK] Inventory completed. Check the JSON report in reports.
)
echo.
pause
exit /b %RC%

:finish_error
echo.
echo [FAILED] Runner could not start.
echo.
pause
exit /b 2
