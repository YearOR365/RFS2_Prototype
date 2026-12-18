@echo off
setlocal EnableExtensions
title RFS2 W16.10-E3 CUDA SHA-256 Validation

echo.
echo ============================================================
echo RFS2 W16.10-E3 CUDA SHA-256 VALIDATION
echo Branch: rfs2/w16-10-e3-gpu-sha256
echo This runner downloads to a separate Desktop staging folder.
echo The source project folder is never modified.
echo ============================================================
echo.

rem Configure the Visual C++ compiler environment when Build Tools are installed.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%V in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%V"
)
if defined VSINSTALL (
    if exist "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" (
        echo [INFO] Loading MSVC x64 build environment...
        call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
    )
)

rem Target the user's GTX 1650 (compute capability 7.5) and limit compile parallelism.
set "TORCH_CUDA_ARCH_LIST=7.5"
set "MAX_JOBS=2"
set "PYTHONUTF8=1"

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0RUN_W16_10_E3_CUDA_VALIDATION.ps1"
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo ERROR: W16.10-E3 CUDA validation failed.
    echo Read the log path printed above.
) else (
    echo.
    echo SUCCESS: W16.10-E3 CUDA validation completed.
)

echo.
pause
exit /b %RC%
