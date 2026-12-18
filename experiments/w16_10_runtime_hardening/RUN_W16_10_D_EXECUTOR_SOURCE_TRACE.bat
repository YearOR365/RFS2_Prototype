@echo off
rem RFS2 W16.10-D EXECUTOR SOURCE TRACE - KEEP-OPEN DIAGNOSTIC RUNNER V2
rem Double-click safe: relaunches itself under CMD /K so the window cannot vanish.

if /i not "%RFS2_TRACE_CHILD%"=="1" (
    set "RFS2_TRACE_CHILD=1"
    "%ComSpec%" /k ""%~f0""
    exit /b
)

setlocal EnableExtensions EnableDelayedExpansion
title RFS2 W16.10-D Executor Source Trace - KEEP OPEN
color 07

set "PROJECT_ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
if not exist "%PROJECT_ROOT%\rfs2\w16_5_adaptive_delta_runtime.py" set "PROJECT_ROOT=%USERPROFILE%\Desktop\RFS2_Prototype"
set "TOOL_DIR=%TEMP%\RFS2_W16_10_D_TRACE"
set "SCRIPT_PATH=%TOOL_DIR%\w16_10_executor_source_trace.py"
set "REPORT_DIR=%PROJECT_ROOT%\experiments\w16_10_runtime_hardening\reports"
set "LOG_FILE=%USERPROFILE%\Desktop\RFS2_EXECUTOR_SOURCE_TRACE_STARTUP.log"
set "SCRIPT_URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/rfs2/w16-10-d-fault-hardening/experiments/w16_10_runtime_hardening/w16_10_executor_source_trace.py"

>"%LOG_FILE%" echo RFS2 W16.10-D Executor Source Trace startup log
>>"%LOG_FILE%" echo Started: %DATE% %TIME%
>>"%LOG_FILE%" echo BAT: %~f0
>>"%LOG_FILE%" echo Project root: %PROJECT_ROOT%

echo ============================================================
echo RFS2 W16.10-D - EXECUTOR SOURCE TRACE - KEEP OPEN V2
echo ============================================================
echo BAT:     "%~f0"
echo Project: "%PROJECT_ROOT%"
echo Log:     "%LOG_FILE%"
echo.

if not exist "%PROJECT_ROOT%\rfs2\w16_5_adaptive_delta_runtime.py" (
    echo [ERROR] Cannot find W16.5 source under project root.
    echo Expected: "%PROJECT_ROOT%\rfs2\w16_5_adaptive_delta_runtime.py"
    >>"%LOG_FILE%" echo ERROR: W16.5 local source is missing.
    goto :failed
)
if not exist "%PROJECT_ROOT%\rfs2\w16_7_gpu_delta_runtime.py" (
    echo [ERROR] Cannot find W16.7 source under project root.
    echo Expected: "%PROJECT_ROOT%\rfs2\w16_7_gpu_delta_runtime.py"
    >>"%LOG_FILE%" echo ERROR: W16.7 local source is missing.
    goto :failed
)

if not exist "%TOOL_DIR%" mkdir "%TOOL_DIR%" >>"%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [ERROR] Cannot create temporary tool directory.
    goto :failed
)
if not exist "%REPORT_DIR%" mkdir "%REPORT_DIR%" >>"%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [ERROR] Cannot create reports directory.
    goto :failed
)

echo [1/4] Downloading trace script...
set "RFS2_TRACE_URL=%SCRIPT_URL%"
set "RFS2_TRACE_SCRIPT=%SCRIPT_PATH%"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri $env:RFS2_TRACE_URL -OutFile $env:RFS2_TRACE_SCRIPT" >>"%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [ERROR] Download failed. Details are in the startup log.
    goto :failed
)
if not exist "%SCRIPT_PATH%" (
    echo [ERROR] Python trace script was not created.
    goto :failed
)
for %%F in ("%SCRIPT_PATH%") do if %%~zF LSS 5000 (
    echo [ERROR] Downloaded script size looks invalid: %%~zF bytes.
    goto :failed
)
echo [OK] Trace script downloaded.

set "PYTHON_EXE="
if exist "%PROJECT_ROOT%\.venv\Scripts\python.exe" set "PYTHON_EXE=%PROJECT_ROOT%\.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%USERPROFILE%\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe" set "PYTHON_EXE=%USERPROFILE%\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%USERPROFILE%\AppData\Local\Programs\Python\Python311\python.exe" set "PYTHON_EXE=%USERPROFILE%\AppData\Local\Programs\Python\Python311\python.exe"
if not defined PYTHON_EXE (
    where python.exe >nul 2>nul
    if not errorlevel 1 set "PYTHON_EXE=python.exe"
)
if not defined PYTHON_EXE (
    echo [ERROR] Python 3.11 was not found.
    >>"%LOG_FILE%" echo ERROR: Python executable was not found.
    goto :failed
)

echo [2/4] Python executable: "%PYTHON_EXE%"
"%PYTHON_EXE%" --version >>"%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [ERROR] Python executable failed.
    goto :failed
)

echo [3/4] Running static trace. No model or CUDA will be started.
echo This may take a little while; output is being logged.
"%PYTHON_EXE%" "%SCRIPT_PATH%" --root "%PROJECT_ROOT%" --output-dir "%REPORT_DIR%" >>"%LOG_FILE%" 2>&1
set "RC=!ERRORLEVEL!"

echo.
echo ============================================================
echo TRACE RESULT
echo ============================================================
type "%LOG_FILE%"
echo.
echo Python exit code: !RC!
echo JSON folder: "%REPORT_DIR%"
echo Startup log: "%LOG_FILE%"
echo.
if not "!RC!"=="0" goto :failed

echo [SUCCESS] Trace completed. Upload the newest JSON report.
echo.
pause
endlocal
exit /b 0

:failed
echo.
echo [FAILED] Runner stopped with an error. This window will remain open.
echo Read the log: "%LOG_FILE%"
echo.
pause
endlocal
exit /b 1
