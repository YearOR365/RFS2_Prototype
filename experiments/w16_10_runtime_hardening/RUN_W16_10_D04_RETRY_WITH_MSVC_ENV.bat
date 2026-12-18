@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RFS2 W16.10-D D04 Retry with MSVC x64 Environment

set "ROOT=C:\Users\Admin\Desktop\RFS2_Prototype"
set "PYTHON=C:\Users\Admin\Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
set "SCRIPT=%TEMP%\w16_10_d_cuda_host_allocation_faults_probe.py"
set "URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/b0c6281b489e339aa057d2b8adfa4aaed5791511bd708e05eaf1efdff88aa77e/experiments/w16_10_runtime_hardening/w16_10_d_cuda_host_allocation_faults_probe.py"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSINSTALL="

echo.
echo ============================================================
echo   RFS2 W16.10-D D04 RETRY — MSVC x64 ENVIRONMENT
echo ============================================================
echo.
echo Locates Visual Studio Build Tools, activates VsDevCmd,
echo verifies cl.exe, then reruns the pinned D04-D06 fault probe.
echo D05 and D06 will rerun as regression checks.
echo No production source, user archive, or checkpoint is modified.
echo.

if not exist "%ROOT%\rfs2\recursive_family.py" goto :missing_source
if not exist "%PYTHON%" goto :missing_python
if not exist "%VSWHERE%" goto :vswhere_missing

for /f "tokens=*" %%I in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VSINSTALL=%%I"

if not defined VSINSTALL goto :vs_instance_missing

set "VSDEVCMD=%VSINSTALL%\Common7\Tools\VsDevCmd.bat"
if not exist "%VSDEVCMD%" goto :vsdevcmd_missing

echo Visual Studio installation:
echo %VSINSTALL%
echo.
echo Activating x64 compiler environment...
call "%VSDEVCMD%" -arch=x64 -host_arch=x64
if errorlevel 1 goto :vsdevcmd_failed

echo.
echo Checking MSVC compiler...
where cl.exe
if errorlevel 1 goto :compiler_missing

echo.
echo Checking CUDA compiler...
if defined CUDA_PATH (
  if exist "%CUDA_PATH%\bin\nvcc.exe" (
    "%CUDA_PATH%\bin\nvcc.exe" --version
  ) else (
    echo WARNING: CUDA_PATH exists but nvcc.exe was not found there.
  )
) else (
  echo WARNING: CUDA_PATH is not defined in this shell.
)

cd /d "%ROOT%" || goto :failed

echo.
echo Downloading commit-pinned D04-D06 probe...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile '%SCRIPT%'"
if errorlevel 1 goto :download_failed

echo.
echo Compiling D04-D06 probe...
"%PYTHON%" -m py_compile "%SCRIPT%"
if errorlevel 1 goto :compile_failed

echo.
echo Running D04/D05/D06 probes with MSVC x64 active...
"%PYTHON%" -u "%SCRIPT%" ^
 --source-root "%ROOT%" ^
 --report-dir "%ROOT%\experiments\w16_10_runtime_hardening\reports"
set "RESULT=%ERRORLEVEL%"

if "%RESULT%"=="0" goto :passed
if "%RESULT%"=="2" goto :partial
goto :probe_failed

:passed
echo.
echo ============================================================
echo   D04 D05 D06: PASS
echo ============================================================
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
pause
exit /b 0

:partial
echo.
echo ============================================================
echo   D04 D05 D06: PARTIAL / BLOCKED
echo ============================================================
echo Inspect the JSON report. A blocked case is NOT a PASS.
echo Report directory:
echo %ROOT%\experiments\w16_10_runtime_hardening\reports
echo.
pause
exit /b 2

:vswhere_missing
echo ERROR: vswhere.exe not found:
echo %VSWHERE%
echo Check whether Visual Studio Installer / Build Tools is installed.
goto :failed

:vs_instance_missing
echo ERROR: No Visual Studio instance with VC x86/x64 tools was found.
echo Install or repair the MSVC C++ x64 build tools component.
goto :failed

:vsdevcmd_missing
echo ERROR: VsDevCmd.bat not found:
echo %VSDEVCMD%
goto :failed

:vsdevcmd_failed
echo ERROR: VsDevCmd.bat could not activate the compiler environment.
goto :failed

:compiler_missing
echo ERROR: cl.exe is still not visible after VsDevCmd activation.
goto :failed

:missing_source
echo ERROR: Required RFS2 source module is missing.
goto :failed

:missing_python
echo ERROR: W16 Python environment not found:
echo %PYTHON%
goto :failed

:download_failed
echo ERROR: Could not download the commit-pinned D04-D06 probe.
goto :failed

:compile_failed
echo ERROR: D04-D06 probe did not compile.
goto :failed

:probe_failed
echo ERROR: D04-D06 probe returned exit code %RESULT%.
echo Do not mark any failed/unrun case as PASS.
echo Inspect the JSON report and traceback.
goto :failed

:failed
echo.
echo No production source, user archive, checkpoint, or main branch was modified.
echo.
pause
