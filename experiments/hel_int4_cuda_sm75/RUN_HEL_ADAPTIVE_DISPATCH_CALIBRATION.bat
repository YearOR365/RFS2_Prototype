@echo off
setlocal EnableExtensions

if /i not "%~1"=="__HEL_INNER__" (
    start "HEL Adaptive Dispatch Calibration" cmd.exe /k ""%~f0" __HEL_INNER__"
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
set "RFS2_USE_FUSED_INT4=0"
set "RFS2_INT4_DISPATCH=fused"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python virtual environment not found.
    goto :fail
)
if not exist "core\mistral" (
    echo ERROR: core\mistral directory not found.
    goto :fail
)
if not exist "hel_int4_cuda_sm75" mkdir "hel_int4_cuda_sm75"
if not exist "backups" mkdir "backups"

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
set "BACKUP=backups\before_adaptive_dispatch_%STAMP%"
mkdir "%BACKUP%"

if exist "core\mistral\hel_int4_cuda_backend.py" (
    copy /y "core\mistral\hel_int4_cuda_backend.py" "%BACKUP%\hel_int4_cuda_backend.py" >nul
)
if exist "reports\hel_int4_dispatch_profile_sm75.json" (
    copy /y "reports\hel_int4_dispatch_profile_sm75.json" "%BACKUP%\hel_int4_dispatch_profile_sm75.json" >nul
    del /q "reports\hel_int4_dispatch_profile_sm75.json"
)

echo.
echo Downloading pinned adaptive dispatcher and calibration benchmark...

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $base='https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/a68ecaac86d9320726ac8685819c5b4fafe2db42da610fb9e380b8804b60e9b2/experiments/hel_int4_cuda_sm75/'; $items=@(@{src='hel_int4_cuda_backend.py';dst='core\mistral\hel_int4_cuda_backend.py';min=5000},@{src='benchmark_hel_int4_dispatch_calibration.py';dst='hel_int4_cuda_sm75\benchmark_hel_int4_dispatch_calibration.py';min=10000},@{src='benchmark_hel_int4_prefill_context_sweep.py';dst='hel_int4_cuda_sm75\benchmark_hel_int4_prefill_context_sweep.py';min=12000}); foreach($item in $items){Invoke-WebRequest -UseBasicParsing -Uri ($base+$item.src) -OutFile $item.dst; if((Get-Item -LiteralPath $item.dst).Length -lt $item.min){throw ('Incomplete download: '+$item.src)}; Write-Host ('Installed '+$item.dst)}"

if errorlevel 1 goto :fail

echo.
echo [1/2] Dispatch calibration smoke test (8 matrices)...
".venv\Scripts\python.exe" ".\hel_int4_cuda_sm75\benchmark_hel_int4_dispatch_calibration.py" --limit 8 --tokens 128 512 1024 2048 --warmup 1 --repeats 2
if errorlevel 1 goto :fail

echo.
echo [2/3] Full calibration (all 98 matrices)...
echo This tests M=128,256,512,1024,2048,4096,8192.
".venv\Scripts\python.exe" ".\hel_int4_cuda_sm75\benchmark_hel_int4_dispatch_calibration.py" --tokens 128 256 512 1024 2048 4096 8192 --warmup 1 --repeats 2
if errorlevel 1 goto :fail
if not exist "reports\hel_int4_dispatch_profile_sm75.json" (
    echo ERROR: full calibration did not produce a dispatch profile.
    goto :fail
)

echo.
echo [3/3] Full-model adaptive prefill validation...
".venv\Scripts\python.exe" ".\hel_int4_cuda_sm75\benchmark_hel_int4_prefill_context_sweep.py" --lengths 128 256 512 1024 --dispatch auto --repeats 2 --warmup 1
if errorlevel 1 goto :fail

echo.
echo SUCCESS: calibration and adaptive full-model validation completed.
echo Inspect:
echo   reports\hel_int4_dispatch_calibration_*.csv
echo   reports\hel_int4_dispatch_profile_sm75.json
echo   reports\hel_int4_prefill_context_sweep_*.csv
echo.
echo Adaptive mode is NOT enabled automatically for normal chat.
echo Restart chat and set RFS2_INT4_DISPATCH=auto only after reviewing the profile.
goto :finish

:fail
echo.
echo ERROR: calibration did not complete.
echo Backend backup, if one existed:
echo %BACKUP%
echo Do not enable RFS2_INT4_DISPATCH=auto without a complete profile.

:finish
echo.
pause
exit /b
