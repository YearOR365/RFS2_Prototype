@echo off
rem RFS2 W16.10-E3 one-click installer / launcher.
rem It installs the pinned validation BAT on the Desktop, then starts it.
if /i not "%~1"=="__RFS2_INSTALLER_CHILD__" (
    cmd.exe /d /k ""%~f0" __RFS2_INSTALLER_CHILD__"
    exit /b
)
shift
setlocal EnableExtensions
title RFS2 W16.10-E3 Auto Installer

set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/7bd3d0f2ba802284e89ee87bc443ef99d9ce3ac6d177f89e57f0fcf8aed0d41a/RUN_W16_10_E3_CUDA_VALIDATION.bat"
set "TARGET=%USERPROFILE%\Desktop\RUN_W16_10_E3_CUDA_VALIDATION.bat"
set "TEMPFILE=%TEMP%\RFS2_E3_VALIDATION_%RANDOM%_%RANDOM%.bat"
set "RC=1"

echo.
echo ============================================================
echo RFS2 W16.10-E3 CUDA VALIDATION - AUTO INSTALLER
echo ============================================================
echo.
echo [1/3] Downloading the fixed validation runner from GitHub...

where curl.exe >nul 2>&1
if errorlevel 1 goto :powershell_download

curl.exe --fail --location --retry 5 --retry-delay 2 --connect-timeout 20 --max-time 180 --silent --show-error "%URL%" --output "%TEMPFILE%"
if not errorlevel 1 goto :check_download

echo [INFO] curl failed. Trying PowerShell TLS 1.2...
if exist "%TEMPFILE%" del /q "%TEMPFILE%" >nul 2>&1

:powershell_download
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile '%TEMPFILE%'"
if errorlevel 1 goto :failed

:check_download
if not exist "%TEMPFILE%" goto :failed
for %%F in ("%TEMPFILE%") do if %%~zF LSS 1000 goto :failed

echo [2/3] Installing the validation runner on the Desktop...
copy /y "%TEMPFILE%" "%TARGET%" >nul
if errorlevel 1 goto :failed
del /q "%TEMPFILE%" >nul 2>&1

echo [3/3] Starting RFS2 W16.10-E3 validation...
echo Installed file: %TARGET%
echo.
call "%TARGET%" __RFS2_KEEP_OPEN_CHILD__
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
    echo AUTO INSTALLER: validation runner finished successfully.
) else (
    echo AUTO INSTALLER: validation runner returned exit code %RC%.
)
echo.
pause
exit /b %RC%

:failed
echo.
echo ERROR: Could not download or install the validation runner.
echo Check the Internet connection and try again.
if exist "%TEMPFILE%" del /q "%TEMPFILE%" >nul 2>&1
echo.
pause
exit /b 1
