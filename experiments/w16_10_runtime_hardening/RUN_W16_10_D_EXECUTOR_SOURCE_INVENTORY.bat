@echo off
setlocal EnableExtensions EnableDelayedExpansion
title RFS2 W16.10-D Executor Source Inventory
color 07

set "BAT_DIR=%~dp0"
set "SCRIPT_NAME=w16_10_executor_source_inventory.py"
set "SCRIPT_PATH="
set "PROJECT_ROOT="
set "REPORT_DIR="
set "LOG_FILE="

echo ============================================================
echo  RFS2 W16.10-D - READ-ONLY EXECUTOR SOURCE INVENTORY
echo ============================================================
echo.
echo BAT location: "%BAT_DIR%"
echo.

rem 1. Explicit override has highest priority.
if defined RFS2_PROJECT_ROOT (
    if exist "%RFS2_PROJECT_ROOT%\rfs2\" set "PROJECT_ROOT=%RFS2_PROJECT_ROOT%"
)

rem 2. BAT located in repository root.
if not defined PROJECT_ROOT if exist "%BAT_DIR%rfs2\" set "PROJECT_ROOT=%BAT_DIR%"

rem 3. BAT located under experiments\w16_10_runtime_hardening.
if not defined PROJECT_ROOT (
    for %%I in ("%BAT_DIR%..\..") do (
        if exist "%%~fI\rfs2\" set "PROJECT_ROOT=%%~fI"
    )
)

rem 4. BAT downloaded/copied to Desktop\RFS2_AI or another helper folder.
if not defined PROJECT_ROOT if exist "C:\Users\Admin\Desktop\RFS2_Prototype\rfs2\" set "PROJECT_ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"

rem 5. Common sibling-folder layouts.
if not defined PROJECT_ROOT (
    for %%I in ("%BAT_DIR%..\RFS2_Prototype") do (
        if exist "%%~fI\rfs2\" set "PROJECT_ROOT=%%~fI"
    )
)

if not defined PROJECT_ROOT (
    echo [ERROR] Could not locate the RFS2 project root.
    echo Set RFS2_PROJECT_ROOT to the full path of RFS2_Prototype.
    goto :finish_error
)

echo Project root: "%PROJECT_ROOT%"
echo.

rem Locate the Python inventory next to this BAT or in the repository.
if exist "%BAT_DIR%%SCRIPT_NAME%" set "SCRIPT_PATH=%BAT_DIR%%SCRIPT_NAME%"
if not defined SCRIPT_PATH if exist "%PROJECT_ROOT%\experiments\w16_10_runtime_hardening\%SCRIPT_NAME%" set "SCRIPT_PATH=%PROJECT_ROOT%\experiments\w16_10_runtime_hardening\%SCRIPT_NAME%"

rem When the BAT was downloaded alone, fetch the pinned branch script.
if not defined SCRIPT_PATH (
    set "SCRIPT_PATH=%TEMP%\RFS2_W16_10_D\%SCRIPT_NAME%"
    for %%I in ("!SCRIPT_PATH!") do if not exist "%%~dpI" mkdir "%%~dpI"
    echo Python inventory script is not beside BAT or in project checkout.
    echo Fetching the versioned script from the project branch...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $u='https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/rfs2/w16-10-d-fault-hardening/experiments/w16_10_runtime_hardening/w16_10_executor_source_inventory.py'; Invoke-WebRequest -UseBasicParsing -Uri $u -OutFile '%TEMP%\RFS2_W16_10_D\%SCRIPT_NAME%'"
    if errorlevel 1 (
        echo [ERROR] Could not download the inventory script.
        echo Download it manually from the branch if network access is blocked.
        goto :finish_error
    )
)

if not exist "%SCRIPT_PATH%" (
    echo [ERROR] Python inventory script not found:
    echo "%SCRIPT_PATH%"
    goto :finish_error
)

set "REPORT_DIR=%PROJECT_ROOT%\experiments\w16_10_runtime_hardening\reports"
if not exist "%REPORT_DIR%\" mkdir "%REPORT_DIR%"
if not exist "%REPORT_DIR%\" (
    echo [ERROR] Cannot create report directory:
    echo "%REPORT_DIR%"
    goto :finish_error
)
set "LOG_FILE=%REPORT_DIR%\executor_source_inventory_console.log"

rem Prefer the project-local venv, then the established W16 venv, then PATH.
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
echo Exit code: !RC!
echo Console log: "%LOG_FILE%"
echo JSON reports: "%REPORT_DIR%"
echo ============================================================
if not "!RC!"=="0" (
    echo.
    echo [FAILED] Inventory did not complete successfully.
) else (
    echo.
    echo [OK] Inventory completed. Check the JSON report in reports.
)
echo.
pause
exit /b !RC!

:finish_error
echo.
echo [FAILED] Runner could not start.
echo.
pause
exit /b 2
