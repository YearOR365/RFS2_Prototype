@echo off
rem Keep the console open even if CMD encounters an early error.
if /i not "%~1"=="__RFS2_KEEP_OPEN_CHILD__" (
    cmd.exe /d /k ""%~f0" __RFS2_KEEP_OPEN_CHILD__"
    exit /b
)
shift
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-E3 CUDA SHA-256 Benchmark
set "RC=1"

echo.
echo ============================================================
echo RFS2 W16.10-E3 CUDA SHA-256 PERFORMANCE / VRAM BENCHMARK
echo Branch: rfs2/w16-10-e3-gpu-sha256
echo Sizes: 1, 8, 32 MiB
echo Chunk sizes: 1, 4, 16, 64 KiB
echo The source project folder is never modified.
echo ============================================================
echo.

set "PYTHON=%USERPROFILE%\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo ERROR: Expected Python virtual environment was not found:
    echo %PYTHON%
    set "RC=2"
    goto :finish
)

rem Initialize the same MSVC x64 environment used for the successful E3 build.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSINSTALL="
rem Use a simple IF/GOTO: Program Files (x86) must not be expanded inside an IF block.
if exist "%VSWHERE%" goto :vswhere_found
echo ERROR: Visual Studio Installer vswhere.exe was not found.
set "RC=3"
goto :finish
:vswhere_found
for /f "usebackq tokens=*" %%V in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%V"
if not defined VSINSTALL (
    echo ERROR: Visual Studio C++ Build Tools were not found.
    set "RC=4"
    goto :finish
)
set "VSDEVCMD=%VSINSTALL%\Common7\Tools\VsDevCmd.bat"
rem The Visual Studio install path may also contain (x86); avoid a parenthesized IF block.
if exist "%VSDEVCMD%" goto :vsdevcmd_found
echo ERROR: VsDevCmd.bat was not found: %VSDEVCMD%
set "RC=5"
goto :finish
:vsdevcmd_found
echo [1/4] Initializing MSVC x64...
call "%VSDEVCMD%" -arch=x64 -host_arch=x64
if errorlevel 1 (
    echo ERROR: VsDevCmd initialization failed.
    set "RC=6"
    goto :finish
)
if not defined VSINSTALLDIR (
    echo ERROR: VSINSTALLDIR was not exported.
    set "RC=7"
    goto :finish
)
if not defined VCINSTALLDIR (
    echo ERROR: VCINSTALLDIR was not exported.
    set "RC=8"
    goto :finish
)
if not defined VCToolsInstallDir (
    echo ERROR: VCToolsInstallDir was not exported.
    set "RC=9"
    goto :finish
)
set "DISTUTILS_USE_SDK=1"
set "MSSdk=1"

rem Match the locally validated PyTorch 2.5.1+cu121 environment.
set "CUDA_V121=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
if exist "%CUDA_V121%\bin\nvcc.exe" (
    set "CUDA_HOME=%CUDA_V121%"
    set "CUDA_PATH=%CUDA_V121%"
    set "PATH=%CUDA_V121%\bin;%PATH%"
) else (
    echo ERROR: CUDA Toolkit 12.1 nvcc.exe was not found.
    set "RC=10"
    goto :finish
)
set "TORCH_CUDA_ARCH_LIST=7.5"
set "MAX_JOBS=2"
set "PYTHONUTF8=1"

rem Download the current E3 branch into an isolated Desktop staging directory.
set "STAMP=%RANDOM%_%RANDOM%"
set "STAGE=%USERPROFILE%\Desktop\RFS2_W16_10_E3_BENCHMARK_%STAMP%"
set "ZIP=%STAGE%\e3-source.zip"
set "EXTRACT=%STAGE%\source"
set "ZIP_URL=https://codeload.github.com/YearOR365/RFS2_Prototype/zip/refs/heads/rfs2/w16-10-e3-gpu-sha256"
set "REPORT=%USERPROFILE%\Desktop\RFS2_W16_10_E3_CUDA_SHA256_BENCHMARK_%STAMP%.json"

mkdir "%STAGE%" >nul 2>&1
if not exist "%STAGE%" (
    echo ERROR: Could not create staging directory: %STAGE%
    set "RC=11"
    goto :finish
)

echo.
echo [2/4] Downloading current E3 source ZIP...
where curl.exe >nul 2>&1
if not errorlevel 1 (
    curl.exe --fail --location --retry 5 --retry-delay 2 --connect-timeout 20 --max-time 180 --silent --show-error "%ZIP_URL%" --output "%ZIP%"
    if errorlevel 1 goto :powershell_download
    goto :extract_zip
)

:powershell_download
echo [INFO] Downloading through PowerShell TLS 1.2...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri '%ZIP_URL%' -OutFile '%ZIP%'"
if errorlevel 1 (
    echo ERROR: Could not download E3 source ZIP.
    set "RC=12"
    goto :finish
)

:extract_zip
if not exist "%ZIP%" (
    echo ERROR: E3 source ZIP was not created.
    set "RC=13"
    goto :finish
)
echo.
echo [3/4] Extracting isolated E3 source...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; Expand-Archive -LiteralPath '%ZIP%' -DestinationPath '%EXTRACT%' -Force"
if errorlevel 1 (
    echo ERROR: Could not extract E3 source ZIP.
    set "RC=14"
    goto :finish
)
set "ROOT="
for /d %%D in ("%EXTRACT%\RFS2_Prototype-*") do set "ROOT=%%~fD"
if not defined ROOT (
    echo ERROR: E3 repository directory was not found after extraction.
    set "RC=15"
    goto :finish
)
if not exist "%ROOT%\experiments\w16_10_runtime_hardening\benchmark_w16_10_e3_cuda_sha256.py" (
    echo ERROR: Benchmark script is missing from downloaded E3 source.
    set "RC=16"
    goto :finish
)

echo.
echo [4/4] Running GPU SHA-256 / CPU hashlib / VRAM benchmark...
echo Stage: %STAGE%
echo Report: %REPORT%
cd /d "%ROOT%" || (
    echo ERROR: Could not enter isolated E3 source directory.
    set "RC=17"
    goto :finish
)

"%PYTHON%" -u "experiments\w16_10_runtime_hardening\benchmark_w16_10_e3_cuda_sha256.py" --sizes-mib 1,8,32 --chunk-kib 1,4,16,64 --warmup 1 --repeats 3 --output "%REPORT%"
set "RC=%ERRORLEVEL%"

:finish
echo.
echo ============================================================
if "%RC%"=="0" (
    echo BENCHMARK COMPLETED.
    echo Review the JSON report for timing, throughput and VRAM.
) else (
    echo BENCHMARK FAILED OR WAS BLOCKED. Exit code %RC%.
    echo Review the messages above.
)
echo ============================================================
echo.
pause
exit /b %RC%
