@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D-B01 On-Disk RFSRF GPU Integration

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "SCRIPT=%TEMP%\w16_10_db01_on_disk_rfsrf_gpu_probe.py"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/31c3696e6d7ef297a55f5089ac95c2f9e19784ec60fc0d4eca85c29c3a3c4c37/experiments/w16_10_runtime_hardening/w16_10_db01_on_disk_rfsrf_gpu_probe.py"

echo.
echo ============================================================
echo   RFS2 W16.10-D-B01 ON-DISK RFSRF GPU INTEGRATION
echo ============================================================
echo.
echo Creates a temporary .rfsrf using the production Writer.
echo Opens it with the production Reader and verifies footer/manifest.
echo Decodes real on-disk Delta leaves through W16.7 GPU XOR.
echo Injects a post-second-commit fault and checks W16.6 rollback.
echo No user archive/checkpoint or production source is modified.
echo.

if not exist "%ROOT%\rfs2\recursive_family.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_5_adaptive_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_6_pinned_transfer_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_7_gpu_delta_runtime.py" goto :missing_source
if not exist "%PYTHON%" goto :missing_python

cd /d "%ROOT%" || goto :failed

echo Downloading commit-pinned on-disk integration probe...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile '%SCRIPT%'"
if errorlevel 1 goto :download_failed

echo.
echo Compiling on-disk GPU integration probe...
"%PYTHON%" -m py_compile "%SCRIPT%"
if errorlevel 1 goto :compile_failed

echo.
echo Running production Writer -> .rfsrf -> Reader -> GPU apply -> rollback...
"%PYTHON%" -u "%SCRIPT%" ^
 --source-root "%ROOT%" ^
 --report-dir "%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "RESULT=%ERRORLEVEL%"

if not "%RESULT%"=="0" goto :probe_failed

echo.
echo ============================================================
echo   ON-DISK RFSRF GPU TRANSACTION INTEGRATION: PASS
echo ============================================================
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
pause
exit /b 0

:missing_source
echo ERROR: One or more required RFS2 source modules are missing.
goto :failed

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:download_failed
echo ERROR: Could not download the commit-pinned on-disk probe.
goto :failed

:compile_failed
echo ERROR: On-disk GPU integration probe did not compile.
goto :failed

:probe_failed
echo ERROR: On-disk GPU integration probe returned exit code %RESULT%.
echo Do not mark the on-disk RFSRF path as passed.
echo Inspect the JSON report and traceback.
goto :failed

:failed
echo.
echo No user archive/checkpoint or production source was modified.
echo main was not modified or merged.
echo.
pause
exit /b 1
