@echo off
setlocal EnableExtensions

if /i not "%~1"=="__HEL_INNER__" (
    start "HEL Tile16 Quick A-B" cmd.exe /k ""%~f0" __HEL_INNER__"
    exit /b
)
shift

cd /d "C:\Users\Admin\Desktop\RFS2_AI"
if errorlevel 1 goto :fail

set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set "TORCH_CUDA_ARCH_LIST=7.5"
set "MAX_JOBS=2"
set "PYTHONPATH=%CD%\vendor\RFS2_Prototype;%CD%"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python virtual environment not found.
    goto :fail
)

rem Locate Visual Studio Build Tools and load the x64 compiler environment.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%I"
)
if defined VSINSTALL if exist "%VSINSTALL%\Common7\Tools\VsDevCmd.bat" (
    call "%VSINSTALL%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
)
if not defined VSCMD_VER (
    echo ERROR: Visual Studio 2022 x64 compiler environment was not loaded.
    echo Open an x64 Native Tools Command Prompt for VS 2022 and rerun this file.
    goto :fail
)

if not exist "hel_int4_cuda_sm75" mkdir "hel_int4_cuda_sm75"
if not exist "reports" mkdir "reports"
if not exist "backups" mkdir "backups"

echo.
echo Downloading pinned Tile16 benchmark and matching CUDA sources...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $root='hel_int4_cuda_sm75'; $sha='4f3ce4c22bc7ad37a2f8bf523001a3cd1352b601bf0bf134c65ee1e122483b73'; $names=@('test_hel_int4_cuda.py','hel_int4_ext.cpp','hel_int4_kernel.cu','benchmark_hel_int4_prefill_tile16.py'); $backup='backups\before_tile16_quick_'+(Get-Date -Format 'yyyyMMdd_HHmmss'); New-Item -ItemType Directory -Force -Path $backup | Out-Null; foreach($name in $names){ $dst=Join-Path $root $name; if(Test-Path -LiteralPath $dst){ Copy-Item -LiteralPath $dst -Destination (Join-Path $backup $name) -Force }; $uri='https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/'+$sha+'/experiments/hel_int4_cuda_sm75/'+$name; Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $dst; if((Get-Item -LiteralPath $dst).Length -lt 1000){ throw ('Incomplete download: '+$name) }; Write-Host ('Installed '+$dst) }; Write-Host ('Previous experiment sources backed up to '+$backup)"
if errorlevel 1 goto :fail

echo.
echo [1/2] Rebuilding cached extension from the Tile16-capable CUDA source...
".venv\Scripts\python.exe" ".\hel_int4_cuda_sm75\test_hel_int4_cuda.py"
if errorlevel 1 goto :fail

echo.
echo [2/2] QUICK REAL-WEIGHT PREFILL A/B
echo Seven layer-0 projections, tokens 128 / 512 / 1024, warmup=1, repeats=2.
echo Compares legacy, Vec8 Tile4, Tile8 and Tile16, including numerical parity.
echo Normal runtime dispatch is not changed; Tile16 remains benchmark-only.
echo.
".venv\Scripts\python.exe" ".\hel_int4_cuda_sm75\benchmark_hel_int4_prefill_tile16.py" --tokens 128 512 1024 --warmup 1 --repeats 2 --limit 7
if errorlevel 1 goto :fail

echo.
echo SUCCESS: Tile16 quick A/B completed.
echo CSV report: reports\hel_int4_prefill_tile16_ab_*.csv
echo Confirm all seven printed tensor names are from model.layers.0.
echo Tile16 is not selected by normal runtime; a full-model A/B is required before any dispatch change.
goto :finish

:fail
echo.
echo ERROR: Tile16 quick A/B did not complete.
echo Normal runtime dispatch was not modified. Previous source files are backed up under backups\.

:finish
echo.
pause
exit /b
