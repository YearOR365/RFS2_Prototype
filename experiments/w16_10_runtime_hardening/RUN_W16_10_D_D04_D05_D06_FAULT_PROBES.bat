@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D D04 D05 D06 CUDA and Host Allocation Fault Probes

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "SCRIPT=%TEMP%\w16_10_d_cuda_host_allocation_faults_probe.py"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/b0c6281b489e339aa057d2b8adfa4aaed5791511bd708e05eaf1efdff88aa77e/experiments/w16_10_runtime_hardening/w16_10_d_cuda_host_allocation_faults_probe.py"

echo.
echo ============================================================
echo   RFS2 W16.10-D D04 D05 D06 FAULT PROBES
echo ============================================================
echo.
echo D04: CUDA SHA backend failure with tiled XOR rollback.
echo D05: CUDA tile allocation OOM with W16.6 fallback.
echo D06: host MemoryError after first CUDA commit with model rollback.
echo Uses a synthetic temporary .rfsrf created by production Writer.
echo No user archive/checkpoint or production source is modified.
echo.

if not exist "%ROOT%\rfs2\recursive_family.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_5_adaptive_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_6_pinned_transfer_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_7_gpu_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_8_gpu_resident_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_9_gpu_integrity_runtime.py" goto :missing_source
if not exist "%PYTHON%" goto :missing_python

cd /d "%ROOT%" || goto :failed

echo Downloading commit-pinned D04-D06 probe...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile '%SCRIPT%'"
if errorlevel 1 goto :download_failed

echo.
echo Compiling D04-D06 probe...
"%PYTHON%" -m py_compile "%SCRIPT%"
if errorlevel 1 goto :compile_failed

echo.
echo Running D04/D05/D06 probes...
"%PYTHON%" -u "%SCRIPT%" ^
 --source-root "%ROOT%" ^
 --report-dir "%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "RESULT=%ERRORLEVEL%"

if "%RESULT%"=="0" goto :passed
if "%RESULT%"=="2" goto :partial
goto :probe_failed

:passed
echo.
echo ============================================================
echo   D04 D05 D06: PASS
echo ============================================================
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
pause
exit /b 0

:partial
echo.
echo ============================================================
echo   D04 D05 D06: PARTIAL / BLOCKED
echo ============================================================
echo Inspect the JSON report. A blocked case is NOT a PASS.
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
pause
exit /b 2

:missing_source
echo ERROR: Required RFS2 source module is missing.
goto :failed

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:download_failed
echo ERROR: Could not download the commit-pinned D04-D06 probe.
goto :failed

:compile_failed
echo ERROR: D04-D06 probe did not compile.
goto :failed

:probe_failed
echo ERROR: D04-D06 probe returned exit code %RESULT%.
echo Do not mark any failed/unrun case as PASS.
echo Inspect the JSON report and traceback.
goto :failed

:failed
echo.
echo No production source, user archive, checkpoint, or main branch was modified.
echo.
pause
exit /b 1
