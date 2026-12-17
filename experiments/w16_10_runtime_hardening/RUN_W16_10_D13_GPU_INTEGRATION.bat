@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D13 GPU Integration Probe

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "SCRIPT=%TEMP%\w16_10_d13_gpu_integration.py"
set "REPORT=%USERPROFILE%\Desktop\w16_10_d13_gpu_integration_report.json"
set "CUDA121=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/fee31c85fc097b5ae0bf126b8101e45deb5cf81a9b0042031a23b30f0756a6a5/experiments/w16_10_runtime_hardening/w16_10_d13_gpu_integration.py"
set "EXPECTED_SHA256=8ac4f4ceb55aceda9a34abedf8a51ba1fd520a36c51397e55adfd684516a2a0e"

echo.
echo ============================================================
echo   RFS2 W16.10-D13 GPU INTEGRATION PROBE
echo ============================================================
echo.

if not exist "%ROOT%\rfs2\w16_7_gpu_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_8_gpu_resident_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_9_gpu_integrity_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\cuda\sha256_chunks.cpp" goto :missing_cuda
if not exist "%ROOT%\rfs2\cuda\sha256_chunks.cu" goto :missing_cuda
if not exist "%PYTHON%" goto :missing_python

cd /d "%ROOT%" || goto :failed

if exist "%CUDA121%\bin\nvcc.exe" (
    set "CUDA_HOME=%CUDA121%"
    set "PATH=%CUDA121%\bin;%PATH%"
    set "TORCH_CUDA_ARCH_LIST=7.5"
    echo CUDA Toolkit 12.1 selected.
) else (
    echo WARNING: CUDA Toolkit 12.1 not found at the expected path.
    echo The Python CUDA toolchain probe will decide whether a compiler is available.
)

if exist "%VCVARS%" (
    call "%VCVARS%" >nul
    echo MSVC Build Tools environment loaded.
) else (
    echo WARNING: vcvars64.bat not found at the expected path.
)

echo Downloading commit-pinned GPU integration probe...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '%URL%' -OutFile '%SCRIPT%'; $h=(Get-FileHash -LiteralPath '%SCRIPT%' -Algorithm SHA256).Hash.ToLower(); Write-Host ('Downloaded SHA256: ' + $h); if($h -ne '%EXPECTED_SHA256%'){ Write-Error 'GPU probe SHA256 mismatch'; exit 5 }"
if errorlevel 1 goto :download_failed

echo.
echo Source identity gate and GPU integration checks starting...
echo GPU: expected GTX 1650 / SM75
echo Report: %REPORT%
echo.

"%PYTHON%" -u "%SCRIPT%" --source-root "%ROOT%" --report "%REPORT%"
set "RUN_RC=%ERRORLEVEL%"

if not "%RUN_RC%"=="0" goto :runner_failed

echo.
echo ============================================================
echo   GPU INTEGRATION PROBE: PASS
echo ============================================================
echo Report: %REPORT%
echo.
pause
exit /b 0

:missing_source
echo ERROR: One or more W16.7/W16.8/W16.9 source files are missing.
goto :failed

:missing_cuda
echo ERROR: W16.9 CUDA sources are missing from "%ROOT%\rfs2\cuda".
goto :failed

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:download_failed
echo ERROR: Could not download or verify the GPU probe script.
goto :failed

:runner_failed
echo.
echo GPU integration probe FAILED with exit code %RUN_RC%.
echo Read the JSON report, if created:
echo %REPORT%
echo.
pause
exit /b %RUN_RC%

:failed
echo.
echo Runner stopped. No W16.7/W16.8/W16.9 source files were changed by this BAT.
echo.
pause
exit /b 1
