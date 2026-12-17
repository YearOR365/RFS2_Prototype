@echo off
setlocal
chcp 65001 >nul
title RFS2 W16.10-D13 Patch and Regression Tests

set "PYTHONUTF8=1"
set "PY=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "SCRIPT=%~dp0w16_10_d13_apply_patch.py"
set "EXPECTED_SHA=d806a465a22fa461e131b7fc959e315e898c83c6cd3d8e26f34772912b915433"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/32fa34df04cc74f003299dbe0841c312ebce085314e0e8fd9d4440548b443ce1/experiments/w16_10_runtime_hardening/w16_10_d13_apply_patch.py"
set "RC=0"

echo ==========================================
echo RFS2 W16.10-D13 PATCH + REGRESSION TESTS
echo ==========================================
echo.

if not exist "%PY%" (
    echo ERROR: W16 Python not found:
    echo "%PY%"
    set "RC=2"
    goto :finish
)

if not exist "%ROOT%\rfs2\w16_9_gpu_integrity_runtime.py" (
    echo ERROR: RFS2 source root not found:
    echo "%ROOT%"
    set "RC=2"
    goto :finish
)

echo Downloading guarded D13 patcher...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $tmp='%SCRIPT%.download'; try { Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile $tmp; $h=(Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLowerInvariant(); Write-Host ('Downloaded SHA256: '+$h); if($h -ne '%EXPECTED_SHA%'){ throw 'SHA256 mismatch'; }; Move-Item -LiteralPath $tmp -Destination '%SCRIPT%' -Force; Write-Host 'SHA256 verification: OK'; } catch { Write-Error $_; if(Test-Path $tmp){Remove-Item $tmp -Force}; exit 3 }"

if errorlevel 1 (
    echo ERROR: Patcher download or verification failed.
    set "RC=3"
    goto :finish
)

echo.
echo Applying source-guarded D13 patch...
"%PY%" "%SCRIPT%" --source-root "%ROOT%" --apply
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :finish

echo.
echo Running W16.9 integrity regression tests...
pushd "%ROOT%"
"%PY%" -m unittest discover -s tests -p "test_rfs2_w16_9_gpu_integrity.py" -v
set "RC=%ERRORLEVEL%"
popd

:finish
echo.
echo ==========================================
echo Exit code: %RC%
echo ==========================================
echo.
if "%RC%"=="0" (
    echo Patch and regression suite completed successfully.
) else (
    echo Patch or regression suite failed. Send the full output.
)
echo.
pause
endlocal & exit /b %RC%
