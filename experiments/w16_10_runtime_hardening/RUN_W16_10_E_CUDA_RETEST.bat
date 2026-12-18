@echo off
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

echo [%DATE% %TIME%] START > "%LOG%"
echo [1/7] RFS2 W16.10-E CUDA Retest
echo ROOT=%ROOT%
echo WORK=%WORK%
echo LOG=%LOG%
echo [1/7] START >> "%LOG%"
echo ROOT=%ROOT% >> "%LOG%"

if not exist "%ROOT%\experiments\w16_10_runtime_hardening" (
  echo ERROR: RFS2 project root not found.
  echo ROOT_ERROR >> "%LOG%"
  pause
  exit /b 2
)

for %%P in ("%ROOT%\.venv\Scripts\python.exe" "%USERPROFILE%\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe" "%LOCALAPPDATA%\Programs\Python\Python311\python.exe") do if not defined PY if exist "%%~P" set "PY=%%~P"
if not defined PY (
  for /f "delims=" %%P in ('where python.exe 2^>nul') do if not defined PY set "PY=%%P"
)
if not defined PY (
  echo ERROR: python.exe not found.
  echo PYTHON_NOT_FOUND >> "%LOG%"
  pause
  exit /b 2
)
echo PY=%PY%
echo PY=%PY% >> "%LOG%"

if not exist "%WORK%" mkdir "%WORK%"
if errorlevel 1 (
  echo ERROR: cannot create WORK directory.
  echo MKWORK_ERROR >> "%LOG%"
  pause
  exit /b 2
)
if not exist "%REPORTS%" mkdir "%REPORTS%"
if errorlevel 1 (
  echo ERROR: cannot create REPORTS directory.
  echo MKREPORTS_ERROR >> "%LOG%"
  pause
  exit /b 2
)

echo [2/7] Downloading pinned integration sources...
echo [2/7] DOWNLOAD_START >> "%LOG%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_serving_generation_isolation.py' -OutFile '%WORK%\w16_10_serving_generation_isolation.py'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_torch_executor_integration.py' -OutFile '%WORK%\w16_10_torch_executor_integration.py'; Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_torch_executor_integration.py' -OutFile '%WORK%\test_w16_10_torch_executor_integration.py'"
set "RC=%ERRORLEVEL%"
echo DOWNLOAD_RC=%RC%
echo DOWNLOAD_RC=%RC% >> "%LOG%"
if not "%RC%"=="0" (
  echo ERROR: source download failed. Check network/PowerShell output above.
  pause
  exit /b 2
)
if not exist "%WORK%\test_w16_10_torch_executor_integration.py" (
  echo ERROR: downloaded test file is missing.
  echo TEST_FILE_MISSING >> "%LOG%"
  pause
  exit /b 2
)

echo [3/7] Checking Python / PyTorch / Transformers / CUDA...
echo [3/7] PYTORCH_CHECK >> "%LOG%"
"%PY%" -c "import sys, torch, transformers; from transformers.cache_utils import DynamicCache; print('Python/PyTorch/Transformers:', sys.version.split()[0], torch.__version__, transformers.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('CUDA runtime:', torch.version.cuda)"
set "RC=%ERRORLEVEL%"
echo DEPENDENCY_RC=%RC%
echo DEPENDENCY_RC=%RC% >> "%LOG%"
if not "%RC%"=="0" (
  echo ERROR: PyTorch/Transformers dependency check failed.
  pause
  exit /b 2
)

echo [4/7] Compiling sources...
echo [4/7] PY_COMPILE >> "%LOG%"
"%PY%" -m py_compile "%WORK%\w16_10_serving_generation_isolation.py" "%WORK%\w16_10_torch_executor_integration.py" "%WORK%\test_w16_10_torch_executor_integration.py"
set "RC=%ERRORLEVEL%"
echo COMPILE_RC=%RC%
echo COMPILE_RC=%RC% >> "%LOG%"
if not "%RC%"=="0" (
  echo ERROR: py_compile failed.
  pause
  exit /b 2
)

echo [5/7] Running 12 PyTorch / CUDA integration tests...
echo [5/7] TESTS_START >> "%LOG%"
cd /d "%WORK%"
if errorlevel 1 (
  echo ERROR: cannot enter WORK directory.
  echo CD_WORK_ERROR >> "%LOG%"
  pause
  exit /b 2
)
"%PY%" -u "%WORK%\test_w16_10_torch_executor_integration.py" > "%REPORTS%\w16_10_e_torch_executor_test_output.txt" 2>&1
set "RC=%ERRORLEVEL%"
echo TESTS_RC=%RC%
echo TESTS_RC=%RC% >> "%LOG%"
type "%REPORTS%\w16_10_e_torch_executor_test_output.txt"
if not "%RC%"=="0" (
  echo ERROR: tests failed. Full log: %REPORTS%\w16_10_e_torch_executor_test_output.txt
  echo TESTS_FAILED >> "%LOG%"
  echo Please send the full output above and the startup log.
  pause
  exit /b 1
)

echo [6/7] Writing result JSON...
(
echo {
echo   "stage": "W16_10_E_TORCH_EXECUTOR_CUDA_RETEST",
echo   "test_output": "w16_10_e_torch_executor_test_output.txt",
echo   "exit_code": 0,
echo   "status": "PASS"
echo }
) > "%REPORTS%\w16_10_e_cuda_retest_result.json"
echo [6/7] RESULT_WRITTEN >> "%LOG%"

echo [7/7] PASS - all enabled tests passed. Reports: %REPORTS%
echo [%DATE% %TIME%] PASS >> "%LOG%"
echo STARTUP LOG: %LOG%
pause
exit /b 0
