@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "PYTHONUTF8=1"
set "PY=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "RFS2_SOURCE_ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "SCRIPT=%~dp0w16_10_d_cpu_probes.py"
set "REPORT=%~dp0results\w16_10_d_cpu_probes.json"

echo ============================================================
echo W16.10-D CPU-only characterization probes
echo ============================================================

if not exist "%PY%" (
    echo ERROR: W16 Python was not found:
    echo %PY%
    exit /b 2
)

if not exist "%RFS2_SOURCE_ROOT%\rfs2\__init__.py" (
    echo ERROR: RFS2 source package was not found:
    echo %RFS2_SOURCE_ROOT%
    echo Edit RFS2_SOURCE_ROOT in this BAT file if your folder differs.
    exit /b 2
)

"%PY%" "%SCRIPT%" --source-root "%RFS2_SOURCE_ROOT%" --output "%REPORT%"
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
    echo RESULT: known gaps reproduced. This is NOT a fault-matrix PASS.
) else (
    echo RESULT: probe incomplete or failed. Exit code: %RC%
)
echo Report: %REPORT%
exit /b %RC%
