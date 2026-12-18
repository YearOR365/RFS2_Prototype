@echo off
if /I not "%RFS2_E_CHILD%"=="1" (
  set "RFS2_E_CHILD=1"
  "%ComSpec%" /k ""%~f0" %*"
  exit /b
)
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-E CUDA Retest

for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if not exist "%ROOT%\experiments\w16_10_runtime_hardening" set "ROOT=%USERPROFILE%\Desktop\RFS2_Prototype"
if not exist "%ROOT%\experiments\w16_10_runtime_hardening" set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"

set "WORK=%TEMP%\rfs2_w16_10_e_cuda_retest"
set "REPORTS=%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "LOG=%USERPROFILE%\Desktop\RFS2_W16_10_E_CUDA_RETEST_STARTUP.log"
set "BASE=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/951de5946db619ac369c024e891305ea65f7be7ac4a1ec7ea5aadd1caf55e6e9/experiments/w16_10_runtime_hardening"
set "PY="

for %%P in ("%ROOT%\.venv\Scripts\python.exe" "%USERPROFILE%\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe" "%LOCALAPPDATA%\Programs\Python\Python311\python.exe") do if not defined PY if exist "%%~P" set "PY=%%~P"
if not defined PY for /f "delims=" %%P in ('where python.exe 2^>nul') do if not defined PY set "PY=%%P"

echo [%DATE% %TIME%] START > "%LOG%"
echo RFS2 W16.10-E CUDA Retest
echo ROOT=%ROOT%
echo WORK=%WORK%
echo LOG=%LOG%

if not exist "%ROOT%\experiments\w16_10_runtime_hardening" (
  echo ERROR: RFS2 project root not found.
  echo [%DATE% %TIME%] ROOT_ERROR >> "%LOG%"
  pause
  exit /b 2
)
if not defined PY (
  echo ERROR: python.exe not found.
  echo [%DATE% %TIME%] PYTHON_ERROR >> "%LOG%"
  pause
  exit /b 2
)
if not exist "%WORK%" mkdir "%WORK%"
if not exist "%REPORTS%" mkdir "%REPORTS%"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_serving_generation_isolation.py' -OutFile '%WORK%\w16_10_serving_generation_isolation.py';Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_torch_executor_integration.py' -OutFile '%WORK%\w16_10_torch_executor_integration.py';Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_torch_executor_integration.py' -OutFile '%WORK%\test_w16_10_torch_executor_integration.py'"
if errorlevel 1 (
  echo ERROR: source download failed.
  echo [%DATE% %TIME%] DOWNLOAD_ERROR >> "%LOG%"
  pause
  exit /b 2
)

"%PY%" -c "import torch, transformers; from transformers.cache_utils import DynamicCache; print('Python/PyTorch/Transformers:', __import__('sys').version.split()[0], torch.__version__, transformers.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
if errorlevel 1 (
  echo ERROR: PyTorch/Transformers dependency check failed.
  echo [%DATE% %TIME%] DEPENDENCY_ERROR >> "%LOG%"
  pause
  exit /b 2
)

"%PY%" -m py_compile "%WORK%\w16_10_serving_generation_isolation.py" "%WORK%\w16_10_torch_executor_integration.py" "%WORK%\test_w16_10_torch_executor_integration.py"
if errorlevel 1 (
  echo ERROR: py_compile failed.
  echo [%DATE% %TIME%] COMPILE_ERROR >> "%LOG%"
  pause
  exit /b 2
)

cd /d "%WORK%"
if errorlevel 1 (
  echo ERROR: cannot enter work directory.
  echo [%DATE% %TIME%] WORKDIR_ERROR >> "%LOG%"
  pause
  exit /b 2
)

"%PY%" -u "%WORK%\test_w16_10_torch_executor_integration.py" > "%REPORTS%\w16_10_e_torch_executor_test_output.txt" 2>&1
set "RC=%ERRORLEVEL%"
echo Tests exit code=%RC%
type "%REPORTS%\w16_10_e_torch_executor_test_output.txt"
if not "%RC%"=="0" (
  echo ERROR: tests failed RC=%RC%
  echo [%DATE% %TIME%] TESTS_FAILED RC=%RC% >> "%LOG%"
  pause
  exit /b %RC%
)

(
echo {
echo   "stage": "W16_10_E_TORCH_EXECUTOR_INTEGRATION",
echo   "test_output": "w16_10_e_torch_executor_test_output.txt",
echo   "exit_code": 0,
echo   "status": "PASS"
echo }
) > "%REPORTS%\w16_10_e_torch_executor_result.json"

echo PASS - see %REPORTS%
echo [%DATE% %TIME%] PASS >> "%LOG%"
pause
exit /b 0
