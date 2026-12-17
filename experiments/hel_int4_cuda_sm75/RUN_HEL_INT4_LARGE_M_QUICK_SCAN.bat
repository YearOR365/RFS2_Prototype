@echo off
setlocal EnableExtensions

if /i not "%~1"=="__HEL_INNER__" (
    start "HEL Large-M Quick Scan" cmd.exe /k ""%~f0" __HEL_INNER__"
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
if not exist "hel_int4_cuda_sm75" mkdir "hel_int4_cuda_sm75"
if not exist "reports" mkdir "reports"

echo.
echo Downloading pinned fast large-M screening benchmark...

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $url='https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/1596f88d22597cabe856aeab8d6ea304cf3b1a4d3ada762311f437562c2f36b8/experiments/hel_int4_cuda_sm75/benchmark_hel_int4_large_m_quick_scan.py'; $dst='hel_int4_cuda_sm75\benchmark_hel_int4_large_m_quick_scan.py'; Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $dst; if((Get-Item -LiteralPath $dst).Length -lt 9000){throw 'Incomplete benchmark download'}; Write-Host ('Installed '+$dst)"
if errorlevel 1 goto :fail

echo.
echo QUICK LARGE-M SCAN
echo Four representative matrix shapes, layer 0.
echo M = 16384, 32768, 65536; warmup=0; repeats=1.
echo The existing dispatcher profile will NOT be modified.
echo.

".venv\Scripts\python.exe" ".\hel_int4_cuda_sm75\benchmark_hel_int4_large_m_quick_scan.py" --layers 0 --tokens 16384 32768 65536 --warmup 0 --repeats 1 --parity-tokens 128 --reserve-mb 512
if errorlevel 1 goto :fail

echo.
echo SUCCESS: quick large-M screening completed.
echo Inspect reports\hel_int4_large_m_quick_scan_*.csv
echo This projection-only scan does not authorize runtime dispatch above 1024.
goto :finish

:fail
echo.
echo ERROR: quick large-M scan did not complete.
echo No existing dispatcher profile was deleted or overwritten.

:finish
echo.
pause
exit /b
