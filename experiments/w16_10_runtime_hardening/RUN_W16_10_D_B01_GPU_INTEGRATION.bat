@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D-B01 GPU Transaction Integration

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "SCRIPT=%TEMP%\w16_10_db01_gpu_integration_probe.py"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/b528e965f78fc5de0fd5bfc35bf45e89d6f6810148c797fb9a47a1df6e867d5e/experiments/w16_10_runtime_hardening/w16_10_db01_gpu_integration_probe.py"

echo.
echo ============================================================
echo   RFS2 W16.10-D-B01 GPU TRANSACTION INTEGRATION
echo ============================================================
echo.
echo Uses real W16.7 CUDA XOR and W16.6 reverse recovery.
echo Synthetic in-memory graph only; no .rfsrf or checkpoint is opened.
echo No production source file is modified.
echo.

if not exist "%ROOT%\rfs2\w16_7_gpu_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_6_pinned_transfer_runtime.py" goto :missing_source
if not exist "%PYTHON%" goto :missing_python

cd /d "%ROOT%" || goto :failed

echo Downloading commit-pinned GPU integration probe...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile '%SCRIPT%'"
if errorlevel 1 goto :download_failed

echo.
echo Compiling GPU integration probe...
"%PYTHON%" -m py_compile "%SCRIPT%"
if errorlevel 1 goto :compile_failed

echo.
echo Running real-CUDA commit and rollback integration...
"%PYTHON%" -u "%SCRIPT%" ^
 --source-root "%ROOT%" ^
 --report-dir "%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "RESULT=%ERRORLEVEL%"

if not "%RESULT%"=="0" goto :probe_failed

echo.
echo ============================================================
echo   W16.10-D-B01 GPU INTEGRATION: PASS
echo ============================================================
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
pause
exit /b 0

:missing_source
echo ERROR: W16.6/W16.7 source modules are missing.
goto :failed

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:download_failed
echo ERROR: Could not download the commit-pinned integration probe.
goto :failed

:compile_failed
echo ERROR: GPU integration probe did not compile.
goto :failed

:probe_failed
echo ERROR: GPU integration probe returned exit code %RESULT%.
echo Do not mark D-B-01 GPU integration as passed.
echo Inspect the JSON report and traceback.
goto :failed

:failed
echo.
echo No source patch or archive modification was performed by this probe.
echo main was not modified or merged.
echo.
pause
exit /b 1
