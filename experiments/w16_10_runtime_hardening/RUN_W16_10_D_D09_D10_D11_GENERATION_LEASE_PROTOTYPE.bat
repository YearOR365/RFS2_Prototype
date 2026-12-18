@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D D09 D10 D11 Generation Lease Prototype

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "WORK=%TEMP%\rfs2_w16_10_d09_d10_d11"
set "MODULE=%WORK%\w16_10_d_transaction_coordinator_prototype.py"
set "PROBE=%WORK%\test_w16_10_d_transaction_coordinator.py"
set "BASE=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/ddbcb90a9846493ed22a402dc53ed56e97baee84dc3c4511b8545f5757491028/experiments/w16_10_runtime_hardening"

echo.
echo ============================================================
echo   RFS2 W16.10-D D09 / D10 / D11 GENERATION LEASE PROTOTYPE
echo ============================================================
echo.
echo D09: cancel checkpoints, worker drain, staging cleanup.
echo D10: cancel-vs-commit arbitration.
echo D11: competing switches, expected-generation CAS, read leases.
echo Standard-library CPU tests only.
echo No production Runtime integration or CUDA test is performed.
echo.

if not exist "%PYTHON%" goto :missing_python
if not exist "%ROOT%" goto :missing_root

if not exist "%WORK%" mkdir "%WORK%"
if not exist "%ROOT%\experiments\w16_10_runtime_hardening\reports" mkdir "%ROOT%\experiments\w16_10_runtime_hardening\reports"

echo Downloading commit-pinned coordinator and probes...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_d_transaction_coordinator_prototype.py' -OutFile '%MODULE%'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_d_transaction_coordinator.py' -OutFile '%PROBE%'"
if errorlevel 1 goto :download_failed

echo.
echo Compiling Python sources...
"%PYTHON%" -m py_compile "%MODULE%" "%PROBE%"
if errorlevel 1 goto :compile_failed

cd /d "%WORK%" || goto :failed

echo.
echo Running D09/D10/D11 probes...
"%PYTHON%" -u "%PROBE%" ^
 --report-dir "%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "RESULT=%ERRORLEVEL%"

if "%RESULT%"=="0" goto :passed
goto :probe_failed

:passed
echo.
echo ============================================================
echo   D09 / D10 / D11 PROTOTYPE: PASS
echo ============================================================
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
echo IMPORTANT: prototype-level CPU PASS only.
echo Production executor integration and Reader concurrency remain untested.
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
echo ERROR: D09/D10/D11 probe exit code %RESULT%.
echo Inspect JSON report and traceback.
goto :failed

:failed
echo.
echo No production source, user archive, checkpoint, or main branch was modified.
echo.
pause
exit /b 1
