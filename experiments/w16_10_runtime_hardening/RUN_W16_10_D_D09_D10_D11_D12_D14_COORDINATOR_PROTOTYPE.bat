@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D D09 D10 D11 D12 D14 Coordinator Prototype

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "WORK=%TEMP%\rfs2_w16_10_d09_d10_d11_d12_d14"
set "BASE=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/0b26b28a979c88f68ba70d7c17362b3dd7e69166455c7c4f21826417a12f762d/experiments/w16_10_runtime_hardening"
set "COORD=%WORK%\w16_10_d_transaction_coordinator_prototype.py"
set "BASETEST=%WORK%\test_w16_10_d_transaction_coordinator.py"
set "EXT=%WORK%\w16_10_d12_d14_retirement_idempotency.py"
set "PROBE=%WORK%\test_w16_10_d12_d14_retirement_idempotency.py"

echo.
echo ============================================================
echo   RFS2 W16.10-D D09 / D10 / D11 / D12 / D14 PROTOTYPE
echo ============================================================
echo.
echo D09: cancellation, worker drain, staging cleanup.
echo D10: cancel-vs-commit arbitration.
echo D11: generation leases and competing switch CAS.
echo D12: post-commit retirement cleanup and retry.
echo D14: idempotent commit replay and transaction-ID collision.
echo Standard-library CPU tests only.
echo Production Runtime is NOT modified or integrated.
echo.

if not exist "%PYTHON%" goto :missing_python
if not exist "%ROOT%" goto :missing_root

if not exist "%WORK%" mkdir "%WORK%"
if not exist "%ROOT%\experiments\w16_10_runtime_hardening\reports" mkdir "%ROOT%\experiments\w16_10_runtime_hardening\reports"

echo Downloading commit-pinned coordinator and tests...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_d_transaction_coordinator_prototype.py' -OutFile '%COORD%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_d_transaction_coordinator.py' -OutFile '%BASETEST%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_d12_d14_retirement_idempotency.py' -OutFile '%EXT%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_d12_d14_retirement_idempotency.py' -OutFile '%PROBE%'"
if errorlevel 1 goto :download_failed

echo.
echo Compiling all Python files...
"%PYTHON%" -m py_compile "%COORD%" "%BASETEST%" "%EXT%" "%PROBE%"
if errorlevel 1 goto :compile_failed

cd /d "%WORK%" || goto :failed

echo.
echo Running combined D09/D10/D11/D12/D14 CPU probes...
"%PYTHON%" -u "%PROBE%" ^
 --report-dir "%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "RESULT=%ERRORLEVEL%"

if "%RESULT%"=="0" goto :passed
goto :probe_failed

:passed
echo.
echo ============================================================
echo   D09 / D10 / D11 / D12 / D14 PROTOTYPE: PASS
echo ============================================================
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
echo IMPORTANT:
echo This is stdlib prototype validation only.
echo No production Runtime, CUDA, archive or inference path is exercised.
echo D14 idempotency is process-local; restart durability is not claimed.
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
echo ERROR: Python source compilation failed.
goto :failed

:probe_failed
echo ERROR: D09/D10/D11/D12/D14 probe exit code %RESULT%.
echo Inspect JSON report and traceback.
goto :failed

:failed
echo.
echo No production source, user archive, checkpoint or main branch was modified.
echo.
pause
exit /b 1
