@echo off
setlocal EnableExtensions
title RFS2 W16.10-E3 CUDA SHA-256 Validation

echo.
echo ============================================================
echo RFS2 W16.10-E3 CUDA SHA-256 VALIDATION
echo Branch: rfs2/w16-10-e3-gpu-sha256
echo The PowerShell runner is downloaded fresh from GitHub.
echo The source project folder is never modified.
echo ============================================================
echo.

rem Always download the current PS1 from the E3 branch to TEMP.
rem Never execute a potentially stale PS1 next to this BAT file.
set "RUNNER_URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/rfs2/w16-10-e3-gpu-sha256/RUN_W16_10_E3_CUDA_VALIDATION.ps1"
set "RUNNER_PS1=%TEMP%\RFS2_W16_10_E3_CUDA_VALIDATION_%RANDOM%_%RANDOM%.ps1"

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

where curl.exe >nul 2>&1
if errorlevel 1 (
    echo ERROR: curl.exe was not found. Windows 10 normally includes curl.exe.
    set "RC=2"
    goto :finish
)

echo [INFO] Downloading the latest PowerShell runner from the E3 branch...
curl.exe --fail --location --retry 3 --silent --show-error "%RUNNER_URL%" --output "%RUNNER_PS1%"
if errorlevel 1 (
    echo ERROR: Failed to download the current PowerShell runner.
    set "RC=3"
    goto :finish
)
if not exist "%RUNNER_PS1%" (
    echo ERROR: Downloaded PowerShell runner was not created.
    set "RC=4"
    goto :finish
)

for %%F in ("%RUNNER_PS1%") do if %%~zF LSS 1000 (
    echo ERROR: Downloaded PowerShell runner is unexpectedly small.
    set "RC=5"
    goto :finish
)

echo [INFO] Starting the freshly downloaded PowerShell runner...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%RUNNER_PS1%"
set "RC=%ERRORLEVEL%"

:finish
if exist "%RUNNER_PS1%" del /q "%RUNNER_PS1%" >nul 2>&1

if not "%RC%"=="0" (
    echo.
    echo ERROR: W16.10-E3 CUDA validation failed. Exit code %RC%.
    echo Read the log path printed above.
) else (
    echo.
    echo SUCCESS: W16.10-E3 CUDA validation completed.
)

echo.
pause
exit /b %RC%
