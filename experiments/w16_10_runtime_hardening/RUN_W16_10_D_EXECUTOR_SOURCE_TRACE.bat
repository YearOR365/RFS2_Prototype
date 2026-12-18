@echo off
setlocal EnableExtensions
title RFS2 W16.10-D Executor Source Trace

set "PROJECT_ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "TOOL_DIR=%TEMP%\RFS2_W16_10_D_TRACE"
set "SCRIPT_PATH=%TOOL_DIR%\w16_10_executor_source_trace.py"
set "REPORT_DIR=%PROJECT_ROOT%\experiments\w16_10_runtime_hardening\reports"
set "LOG_FILE=%REPORT_DIR%\executor_source_trace_console.log"
set "SCRIPT_URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/rfs2/w16-10-d-fault-hardening/experiments/w16_10_runtime_hardening/w16_10_executor_source_trace.py"

echo ============================================================
echo RFS2 W16.10-D - EXECUTOR SOURCE TRACE
echo ============================================================
echo BAT location: "%~f0"
echo Project root: "%PROJECT_ROOT%"
echo.

if not exist "%PROJECT_ROOT%\rfs2\w16_5_adaptive_delta_runtime.py" (
    echo [ERROR] Expected local W16 project source not found:
    echo "%PROJECT_ROOT%\rfs2\w16_5_adaptive_delta_runtime.py"
    goto :failed
)
if not exist "%PROJECT_ROOT%\rfs2\w16_7_gpu_delta_runtime.py" (
    echo [ERROR] Expected local W16.7 source not found:
    echo "%PROJECT_ROOT%\rfs2\w16_7_gpu_delta_runtime.py"
    goto :failed
)

if not exist "%TOOL_DIR%" mkdir "%TOOL_DIR%"
if not exist "%REPORT_DIR%" mkdir "%REPORT_DIR%"

echo [1/3] Downloading read-only trace script...
set "RFS2_TRACE_URL=%SCRIPT_URL%"
set "RFS2_TRACE_SCRIPT=%SCRIPT_PATH%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; Invoke-WebRequest -UseBasicParsing -Uri $env:RFS2_TRACE_URL -OutFile $env:RFS2_TRACE_SCRIPT"
if errorlevel 1 (
    echo [ERROR] Could not download the trace script.
    goto :failed
)
if not exist "%SCRIPT_PATH%" (
    echo [ERROR] Trace script was not created.
    goto :failed
)
for %%F in ("%SCRIPT_PATH%") do if %%~zF LSS 1000 (
    echo [ERROR] Downloaded trace script is unexpectedly small.
    goto :failed
)
echo [OK] Trace script downloaded.
echo.

set "PYTHON_EXE="
if exist "%PROJECT_ROOT%\.venv\Scripts\python.exe" set "PYTHON_EXE=%PROJECT_ROOT%\.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe" set "PYTHON_EXE=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
if not defined PYTHON_EXE (
    where python >nul 2>nul
    if not errorlevel 1 set "PYTHON_EXE=python"
)
if not defined PYTHON_EXE (
    echo [ERROR] Python 3 was not found.
    goto :failed
)

echo [2/3] Python:
echo "%PYTHON_EXE%"
"%PYTHON_EXE%" --version
echo.

echo [3/3] Tracing local source without importing project modules...
"%PYTHON_EXE%" "%SCRIPT_PATH%" --root "%PROJECT_ROOT%" --output-dir "%REPORT_DIR%" > "%LOG_FILE%" 2>&1
set "RC=%ERRORLEVEL%"

echo.
echo ============================================================
echo TRACE OUTPUT
echo ============================================================
if exist "%LOG_FILE%" type "%LOG_FILE%"
echo.
echo Exit code: %RC%
echo Report directory: "%REPORT_DIR%"
echo Console log: "%LOG_FILE%"
echo.

if not "%RC%"=="0" (
    echo [FAILED] Trace incomplete or source files missing.
    goto :failed
)

echo [SUCCESS] Source trace completed.
echo Upload the newest w16_10_executor_source_trace_*.json to GitHub.
echo.
pause
exit /b 0

:failed
echo.
echo [FAILED] Check the error and console log above.
echo.
pause
exit /b 1
