@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D D01 D02 D03 D07 D08 Fault Probes

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "SCRIPT=%TEMP%\w16_10_d_reader_worker_faults_probe.py"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/83baa9ee31f5c27308b2dc74393e0c922053f27668d76700c77ca9779f8177e1/experiments/w16_10_runtime_hardening/w16_10_d_reader_worker_faults_probe.py"

echo.
echo ============================================================
echo   RFS2 W16.10-D READER / WORKER FAULT PROBES
echo ============================================================
echo.
echo Runs D01 footer, D02 payload, D03 descriptor, D07 short-read,
echo and D08 decoder-worker fault with model rollback.
echo All archive corruptions use isolated temporary copies.
echo D08 uses real CUDA W16.7 apply and W16.6 rollback.
echo No user archive/checkpoint or production source is modified.
echo.

if not exist "%ROOT%\rfs2\recursive_family.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_5_adaptive_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_6_pinned_transfer_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_7_gpu_delta_runtime.py" goto :missing_source
if not exist "%PYTHON%" goto :missing_python

cd /d "%ROOT%" || goto :failed

echo Downloading commit-pinned fault probes...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile '%SCRIPT%'"
if errorlevel 1 goto :download_failed

echo.
echo Compiling fault probe...
"%PYTHON%" -m py_compile "%SCRIPT%"
if errorlevel 1 goto :compile_failed

echo.
echo Running D01/D02/D03/D07 and D08 probes...
"%PYTHON%" -u "%SCRIPT%" ^
 --source-root "%ROOT%" ^
 --report-dir "%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "RESULT=%ERRORLEVEL%"

if not "%RESULT%"=="0" goto :probe_failed

echo.
echo ============================================================
echo   D01 D02 D03 D07 D08: PASS
echo ============================================================
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
pause
exit /b 0

:missing_source
echo ERROR: Required RFS2 source module is missing.
goto :failed

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:download_failed
echo ERROR: Could not download the commit-pinned fault probe.
goto :failed

:compile_failed
echo ERROR: Fault probe did not compile.
goto :failed

:probe_failed
echo ERROR: Fault probe returned exit code %RESULT%.
echo Do not mark any failed/unrun case as PASS.
echo Inspect the JSON report and traceback.
goto :failed

:failed
echo.
echo No production source, user archive, checkpoint, or main branch was modified.
echo.
pause
exit /b 1
