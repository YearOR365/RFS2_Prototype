@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D-B01 Reverse Rollback Probe

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "SCRIPT=%TEMP%\w16_10_db01_reverse_rollback_probe.py"
set "REPORT=%USERPROFILE%\Desktop\w16_10_db01_reverse_rollback_report.json"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/2810461bcb767701edd9e1d980fe37ec1c410f6187a13172a634551a54b1b958/experiments/w16_10_runtime_hardening/w16_10_db01_reverse_rollback_probe.py"
set "EXPECTED_SHA256=b56e15281ef8438c9b4c9d50bbf4cf4603a2818510a032f0d773ecd7522c9569"

echo.
echo ============================================================
echo   RFS2 W16.10-D-B01 REVERSE ROLLBACK PROBE
echo ============================================================
echo.
echo CPU-only synthetic graph probe. No CUDA or archive writes.
echo.

if not exist "%ROOT%\rfs2\w16_5_adaptive_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_6_pinned_transfer_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_7_gpu_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_8_gpu_resident_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_9_gpu_integrity_runtime.py" goto :missing_source
if not exist "%PYTHON%" goto :missing_python

cd /d "%ROOT%" || goto :failed

echo Downloading commit-pinned probe...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '%URL%' -OutFile '%SCRIPT%'; $h=(Get-FileHash -LiteralPath '%SCRIPT%' -Algorithm SHA256).Hash.ToLower(); Write-Host ('Downloaded SHA256: ' + $h); if($h -ne '%EXPECTED_SHA256%'){ Write-Error 'Probe SHA256 mismatch'; exit 5 }"
if errorlevel 1 goto :download_failed

echo.
echo Exact source identity gate and reverse rollback tests starting...
echo Report: %REPORT%
echo.

"%PYTHON%" -u "%SCRIPT%" --source-root "%ROOT%" --report "%REPORT%"
set "RUN_RC=%ERRORLEVEL%"

if not "%RUN_RC%"=="0" goto :runner_failed

echo.
echo ============================================================
echo   REVERSE ROLLBACK FEASIBILITY: PASS
echo ============================================================
echo Report: %REPORT%
echo.
pause
exit /b 0

:missing_source
echo ERROR: One or more exact W16.5-W16.9 source modules are missing.
goto :failed

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:download_failed
echo ERROR: Could not download or verify the probe script.
goto :failed

:runner_failed
echo.
echo Reverse rollback feasibility probe FAILED with exit code %RUN_RC%.
echo Read the JSON report, if created:
echo %REPORT%
echo.
pause
exit /b %RUN_RC%

:failed
echo.
echo Runner stopped. No production source files were changed by this BAT.
echo.
pause
exit /b 1
