@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D Executor Generation Lease Adapter Prototype

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "WORK=%TEMP%\rfs2_w16_10_executor_generation_adapter"
set "BASE=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/e2af17482d0e8f5aa710f64e138eeb591e8c2ef6a530532072873b6909c6eaf7/experiments/w16_10_runtime_hardening"

set "COORD=%WORK%\w16_10_d_transaction_coordinator_prototype.py"
set "BASETEST=%WORK%\test_w16_10_d_transaction_coordinator.py"
set "D12EXT=%WORK%\w16_10_d12_d14_retirement_idempotency.py"
set "D12TEST=%WORK%\test_w16_10_d12_d14_retirement_idempotency.py"
set "ADAPTER=%WORK%\w16_10_executor_generation_adapter.py"
set "PROBE=%WORK%\test_w16_10_executor_generation_adapter.py"

echo.
echo ============================================================
echo   RFS2 W16.10-D EXECUTOR GENERATION LEASE ADAPTER
echo ============================================================
echo.
echo Re-runs D09/D10/D11/D12/D14 prototype tests.
echo Adds request-scoped Executor generation lease tests:
echo   - synchronous request across concurrent publication
echo   - next request sees Target
echo   - streaming iterator holds lease until exhaustion
echo   - explicit stream close releases lease
echo   - Future completion retains lease until result
echo   - executor/stream failures release lease
echo   - awaitable results fail closed
echo.
echo Expected: 27 standard-library CPU tests.
echo No real PyTorch Executor or production Runtime integration.
echo.

if not exist "%PYTHON%" goto :missing_python
if not exist "%ROOT%" goto :missing_root

if not exist "%WORK%" mkdir "%WORK%"
if not exist "%ROOT%\experiments\w16_10_runtime_hardening\reports" mkdir "%ROOT%\experiments\w16_10_runtime_hardening\reports"

echo Downloading commit-pinned sources and tests...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_d_transaction_coordinator_prototype.py' -OutFile '%COORD%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_d_transaction_coordinator.py' -OutFile '%BASETEST%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_d12_d14_retirement_idempotency.py' -OutFile '%D12EXT%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_d12_d14_retirement_idempotency.py' -OutFile '%D12TEST%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_executor_generation_adapter.py' -OutFile '%ADAPTER%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_executor_generation_adapter.py' -OutFile '%PROBE%'"
if errorlevel 1 goto :download_failed

echo.
echo Compiling all six Python files...
"%PYTHON%" -m py_compile "%COORD%" "%BASETEST%" "%D12EXT%" "%D12TEST%" "%ADAPTER%" "%PROBE%"
if errorlevel 1 goto :compile_failed

cd /d "%WORK%" || goto :failed

echo.
echo Running combined D09/D10/D11/D12/D14 + Executor adapter probes...
"%PYTHON%" -u "%PROBE%" ^
 --report-dir "%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "RESULT=%ERRORLEVEL%"

if "%RESULT%"=="0" goto :passed
goto :probe_failed

:passed
echo.
echo ============================================================
echo   EXECUTOR GENERATION LEASE ADAPTER PROTOTYPE: PASS
echo ============================================================
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
echo Prototype-only. It does not exercise the real PyTorch Executor.
echo Published model payloads must be immutable per generation.
echo.
pause
exit /b 0

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:missing_root
echo ERROR: RFS2 project root not found:
echo %ROOT%
goto :failed

:download_failed
echo ERROR: Could not download commit-pinned prototype files.
goto :failed

:compile_failed
echo ERROR: Python compilation failed.
goto :failed

:probe_failed
echo ERROR: Executor adapter probe exit code %RESULT%.
echo Inspect JSON report and traceback.
goto :failed

:failed
echo.
echo No production source, user archive, checkpoint or main branch was modified.
echo.
pause
exit /b 1
