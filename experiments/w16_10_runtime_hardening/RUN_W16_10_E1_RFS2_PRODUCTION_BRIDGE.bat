@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-E1 Production Bridge

for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if not exist "%ROOT%\rfs2\recursive_family.py" set "ROOT=%USERPROFILE%\Desktop\RFS2_Prototype"
set "REPORTS=%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "LOG=%REPORTS%\w16_10_e1_rfs2_production_bridge.log"
set "OUT=%REPORTS%\w16_10_e1_rfs2_production_bridge_tests.txt"
set "PY="

echo RFS2 W16.10-E1 - RFS2 Production Bridge
echo ROOT=%ROOT%
if not exist "%ROOT%\rfs2\recursive_family.py" (
  echo ERROR: pinned RFS2 source package is missing. Switch to the E1 branch first.
  pause
  exit /b 2
)
for %%P in ("%ROOT%\.venv\Scripts\python.exe" "%USERPROFILE%\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe" "%LOCALAPPDATA%\Programs\Python\Python311\python.exe") do if not defined PY if exist "%%~P" set "PY=%%~P"
if not defined PY (
  for /f "delims=" %%P in ('where python.exe 2^>nul') do if not defined PY set "PY=%%P"
)
if not defined PY (
  echo ERROR: python.exe not found.
  pause
  exit /b 2
)
if not exist "%REPORTS%" mkdir "%REPORTS%"
if errorlevel 1 (
  echo ERROR: cannot create reports directory.
  pause
  exit /b 2
)
echo [%DATE% %TIME%] START > "%LOG%"
echo PY=%PY%>> "%LOG%"
cd /d "%ROOT%"
if errorlevel 1 (
  echo ERROR: cannot enter project root.
  echo ROOT_CHANGE_DIR_ERROR>> "%LOG%"
  pause
  exit /b 2
)

echo [1/5] Python / PyTorch / NumPy / Safetensors
"%PY%" -c "import sys, torch, numpy, safetensors; print('Python:',sys.version.split()[0]); print('PyTorch:',torch.__version__); print('NumPy:',numpy.__version__); print('Safetensors:',safetensors.__version__); print('CUDA:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
set "RC=%ERRORLEVEL%"
echo DEPENDENCY_RC=%RC%>> "%LOG%"
if not "%RC%"=="0" (
  echo ERROR: required dependency check failed.
  pause
  exit /b 2
)

echo [2/5] Verify exact RFS2 source SHA-256 pins
"%PY%" -c "import sys;sys.path.insert(0,r'%ROOT%\experiments\w16_10_runtime_hardening');from w16_10_e1_rfs2_production_bridge import verify_pinned_rfs2_sources; r=verify_pinned_rfs2_sources(r'%ROOT%');print('PINNED SOURCES:',r['source_count'],'PASS')"
set "RC=%ERRORLEVEL%"
echo SOURCE_PIN_RC=%RC%>> "%LOG%"
if not "%RC%"=="0" (
  echo ERROR: one or more production source files differ from the pins.
  pause
  exit /b 2
)

echo [3/5] Compile RFS2 production modules and integration code
"%PY%" -m compileall -q "%ROOT%\rfs2"
if errorlevel 1 (
  echo ERROR: RFS2 compileall failed.
  echo COMPILE_RFS2_ERROR>> "%LOG%"
  pause
  exit /b 2
)
"%PY%" -m py_compile "%ROOT%\experiments\w16_10_runtime_hardening\w16_10_serving_generation_isolation.py" "%ROOT%\experiments\w16_10_runtime_hardening\w16_10_torch_executor_integration.py" "%ROOT%\experiments\w16_10_runtime_hardening\w16_10_e1_rfs2_production_bridge.py" "%ROOT%\experiments\w16_10_runtime_hardening\test_w16_10_e1_rfs2_production_bridge.py"
set "RC=%ERRORLEVEL%"
echo COMPILE_RC=%RC%>> "%LOG%"
if not "%RC%"=="0" (
  echo ERROR: bridge py_compile failed.
  pause
  exit /b 2
)

echo [4/5] Run real RFSRF Reader / W16.5 / private Target tests
"%PY%" -u "%ROOT%\experiments\w16_10_runtime_hardening\test_w16_10_e1_rfs2_production_bridge.py" > "%OUT%" 2>&1
set "RC=%ERRORLEVEL%"
echo TESTS_RC=%RC%>> "%LOG%"
type "%OUT%"
if not "%RC%"=="0" (
  echo ERROR: W16.10-E1 tests failed. Full output: %OUT%
  pause
  exit /b 1
)

echo [5/5] Write result
(
echo {
echo   "stage": "W16_10_E1_RFS2_PRODUCTION_BRIDGE",
echo   "tests_exit_code": 0,
echo   "status": "PASS",
echo   "test_output": "w16_10_e1_rfs2_production_bridge_tests.txt"
echo }
) > "%REPORTS%\w16_10_e1_rfs2_production_bridge_result.json"
echo [%DATE% %TIME%] PASS>> "%LOG%"
echo PASS. Reports: %REPORTS%
pause
exit /b 0
