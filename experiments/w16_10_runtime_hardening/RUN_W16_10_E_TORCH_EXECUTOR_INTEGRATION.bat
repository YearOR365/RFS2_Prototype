@echo off
if /I not "%RFS2_E_CHILD%"=="1" (
  set "RFS2_E_CHILD=1"
  "%ComSpec%" /k ""%~f0" %*"
  exit /b
)
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-E PyTorch Executor Integration

for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if not exist "%ROOT%\experiments\w16_10_runtime_hardening" set "ROOT=%USERPROFILE%\Desktop\RFS2_Prototype"
if not exist "%ROOT%\experiments\w16_10_runtime_hardening" set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"

set "WORK=%TEMP%\rfs2_w16_10_e_torch_integration"
set "REPORTS=%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "LOG=%USERPROFILE%\Desktop\RFS2_W16_10_E_TORCH_INTEGRATION_STARTUP.log"
set "BASE=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/d9e9f02fe8be0040d14d0b06adbd95106495f6eee685e6d43d84640e16c54dd0/experiments/w16_10_runtime_hardening"
set "PY="

for %%P in ("%ROOT%\.venv\Scripts\python.exe" "%USERPROFILE%\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe" "%LOCALAPPDATA%\Programs\Python\Python311\python.exe") do if not defined PY if exist "%%~P" set "PY=%%~P"
if not defined PY for /f "delims=" %%P in ('where python.exe 2^>nul') do if not defined PY set "PY=%%P"

echo [%DATE% %TIME%] START > "%LOG%"
echo RFS2 W16.10-E - PyTorch Executor / DynamicCache integration
echo ROOT=%ROOT%
echo WORK=%WORK%
echo LOG=%LOG%

if not exist "%ROOT%\experiments\w16_10_runtime_hardening" goto :fail_root
if not defined PY goto :fail_python
if not exist "%WORK%" mkdir "%WORK%"
if not exist "%REPORTS%" mkdir "%REPORTS%"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_serving_generation_isolation.py' -OutFile '%WORK%\w16_10_serving_generation_isolation.py';Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/w16_10_torch_executor_integration.py' -OutFile '%WORK%\w16_10_torch_executor_integration.py';Invoke-WebRequest -UseBasicParsing -Uri '%BASE%/test_w16_10_torch_executor_integration.py' -OutFile '%WORK%\test_w16_10_torch_executor_integration.py'"
if errorlevel 1 goto :fail_download

"%PY%" -c "import torch, transformers; from transformers.cache_utils import DynamicCache; print('Python/PyTorch/Transformers:', __import__('sys').version.split()[0], torch.__version__, transformers.__version__); print('CUDA available:', torch.cuda.is_available())"
if errorlevel 1 goto :fail_dependencies

"%PY%" -m py_compile "%WORK%\w16_10_serving_generation_isolation.py" "%WORK%\w16_10_torch_executor_integration.py" "%WORK%\test_w16_10_torch_executor_integration.py"
if errorlevel 1 goto :fail_compile

cd /d "%WORK%" || goto :fail_workdir
"%PY%" -u "%WORK%\test_w16_10_torch_executor_integration.py" > "%REPORTS%\w16_10_e_torch_executor_test_output.txt" 2>&1
set "RC=%ERRORLEVEL%"
echo Tests exit code=%RC%
type "%REPORTS%\w16_10_e_torch_executor_test_output.txt"
if not "%RC%"=="0" goto :fail_tests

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

:fail_root
echo ERROR: RFS2 project root not found >> "%LOG%"
goto :fail
:fail_python
echo ERROR: python.exe not found >> "%LOG%"
goto :fail
:fail_download
echo ERROR: source download failed >> "%LOG%"
goto :fail
:fail_dependencies
echo ERROR: PyTorch/Transformers dependency check failed >> "%LOG%"
goto :fail
:fail_compile
echo ERROR: py_compile failed >> "%LOG%"
goto :fail
:fail_workdir
echo ERROR: cannot enter work directory >> "%LOG%"
goto :fail
:fail_tests
echo ERROR: tests failed RC=%RC% >> "%LOG%"
goto :fail

:fail
echo FAILED. See %LOG%
echo [%DATE% %TIME%] FAILED >> "%LOG%"
pause
exit /b 1
