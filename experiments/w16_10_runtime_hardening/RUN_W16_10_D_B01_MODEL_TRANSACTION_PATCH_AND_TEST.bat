@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D-B01 Model Transaction Patch and Tests

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "PATCHER=%TEMP%\w16_10_db01_apply_patch.py"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/97879f95dd27a1d694a727c532e20d610ba8d5ad65729465844c4f7e721c85b2/experiments/w16_10_runtime_hardening/w16_10_db01_apply_patch.py"
set "EXPECTED_SHA256=1dba26f6f39fef66e1626a3f7c2326bca74f628854db31b6d0636f91e2886ad9"
set "REPORT=%USERPROFILE%\Desktop\w16_10_db01_model_transaction_test.log"

echo.
echo ============================================================
echo   RFS2 W16.10-D-B01 MODEL TRANSACTION PATCH
echo ============================================================
echo.
echo This guarded patch changes only W16.7 and adds one test module.
echo A pristine W16.7 backup will be kept beside the source file.
echo.

if not exist "%ROOT%\rfs2\w16_5_adaptive_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_6_pinned_transfer_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_7_gpu_delta_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_8_gpu_resident_runtime.py" goto :missing_source
if not exist "%ROOT%\rfs2\w16_9_gpu_integrity_runtime.py" goto :missing_source
if not exist "%ROOT%\tests\test_rfs2_w16_7_gpu_delta.py" goto :missing_tests
if not exist "%PYTHON%" goto :missing_python

cd /d "%ROOT%" || goto :failed

echo Downloading commit-pinned W16.7 patcher...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '%URL%' -OutFile '%PATCHER%'; $h=(Get-FileHash -LiteralPath '%PATCHER%' -Algorithm SHA256).Hash.ToLower(); Write-Host ('Downloaded SHA256: ' + $h); if($h -ne '%EXPECTED_SHA256%'){ Write-Error 'Patch file SHA256 mismatch'; exit 5 }"
if errorlevel 1 goto :download_failed

echo.
echo Applying guarded W16.7 model rollback patch...
"%PYTHON%" -u "%PATCHER%" --source-root "%ROOT%" --apply
if errorlevel 1 goto :patch_failed

echo.
echo Compiling patched W16.7 and both regression modules...
"%PYTHON%" -m py_compile ^
 "%ROOT%\rfs2\w16_7_gpu_delta_runtime.py" ^
 "%ROOT%\tests\test_rfs2_w16_7_gpu_delta.py" ^
 "%ROOT%\tests\test_rfs2_w16_10_model_transaction.py"
if errorlevel 1 goto :compile_failed

echo.
echo Running existing W16.7 regression suite...
"%PYTHON%" -m unittest discover -s tests -p "test_rfs2_w16_7_gpu_delta.py" -v
if errorlevel 1 goto :w167_tests_failed

echo.
echo Running W16.10-D-B01 model transaction tests...
"%PYTHON%" -m unittest discover -s tests -p "test_rfs2_w16_10_model_transaction.py" -v
if errorlevel 1 goto :new_tests_failed

echo.
echo ============================================================
echo   W16.10-D-B01 PATCH + REGRESSION TESTS: PASS
echo ============================================================
echo W16.7 backup:
echo %ROOT%\rfs2\w16_7_gpu_delta_runtime.py.w16_10_db01.bak
echo New tests:
echo %ROOT%\tests\test_rfs2_w16_10_model_transaction.py
echo.
pause
exit /b 0

:missing_source
echo ERROR: One or more W16.5-W16.9 source modules are missing.
goto :failed

:missing_tests
echo ERROR: Existing W16.7 regression test module is missing.
goto :failed

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:download_failed
echo ERROR: Could not download or verify the commit-pinned patcher.
goto :failed

:patch_failed
echo ERROR: Guarded patcher failed. Review the SHA checks and patcher output.
goto :failed

:compile_failed
echo ERROR: Python syntax compilation failed after patch application.
echo The pristine W16.7 backup is available. Do not run RFS2 until reviewed.
goto :failed

:w167_tests_failed
echo ERROR: Existing W16.7 regression tests failed.
echo Keep the backup and do not use the patched Runtime pending review.
goto :failed

:new_tests_failed
echo ERROR: New W16.10-D-B01 transaction tests failed.
echo Keep the backup and do not use the patched Runtime pending review.
goto :failed

:failed
echo.
echo No merge to main has been performed.
echo Review console output before proceeding.
echo.
pause
exit /b 1
