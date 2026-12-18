@echo off
rem Keep the console alive even if CMD encounters an early parse/runtime error.
if /i not "%~1"=="__RFS2_KEEP_OPEN_CHILD__" (
    cmd.exe /d /k ""%~f0" __RFS2_KEEP_OPEN_CHILD__"
    exit /b
)
shift
setlocal EnableExtensions
title RFS2 W16.10-E3 CUDA SHA-256 Validation

echo.
echo ============================================================
echo RFS2 W16.10-E3 CUDA SHA-256 VALIDATION
echo Branch: rfs2/w16-10-e3-gpu-sha256
echo The PowerShell runner is downloaded fresh from GitHub.
echo The source project folder is never modified.
echo ============================================================
echo.

rem Always download the commit-pinned PS1 from the E3 branch to TEMP.
rem Never execute a potentially stale PS1 next to this BAT file.
set "RUNNER_URL=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/64be2f1072a35fb340369a617c05c177f51249a7d2303635f80adbb566ee4543/RUN_W16_10_E3_CUDA_VALIDATION.ps1"
set "RUNNER_PS1=%TEMP%\RFS2_W16_10_E3_CUDA_VALIDATION_%RANDOM%_%RANDOM%.ps1"

rem Initialize MSVC through VsDevCmd. Calling vcvars64.bat directly can
rem leave VSINSTALLDIR stale, so NVCC builds an invalid path to vcvars64.bat.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSINSTALL="
rem Use a simple IF/GOTO here: Program Files (x86) must not be expanded inside an IF block.
if exist "%VSWHERE%" goto :vswhere_found
echo ERROR: Visual Studio Installer vswhere.exe was not found.
set "RC=6"
goto :finish
:vswhere_found
for /f "usebackq tokens=*" %%V in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%V"
if not defined VSINSTALL (
    echo ERROR: No Visual Studio instance with VC x86/x64 tools was found.
    set "RC=7"
    goto :finish
)
set "VSDEVCMD=%VSINSTALL%\Common7\Tools\VsDevCmd.bat"
rem The Visual Studio install path may also contain (x86); avoid a parenthesized IF block.
if exist "%VSDEVCMD%" goto :vsdevcmd_found
echo ERROR: VsDevCmd.bat was not found: %VSDEVCMD%
set "RC=8"
goto :finish
:vsdevcmd_found
echo [INFO] Initializing MSVC x64 environment through VsDevCmd...
call "%VSDEVCMD%" -arch=x64 -host_arch=x64
if errorlevel 1 (
    echo ERROR: VsDevCmd could not initialize the MSVC x64 environment.
    set "RC=9"
    goto :finish
)
if not defined VSINSTALLDIR (
    echo ERROR: VsDevCmd did not export VSINSTALLDIR.
    set "RC=10"
    goto :finish
)
if not defined VCINSTALLDIR (
    echo ERROR: VsDevCmd did not export VCINSTALLDIR.
    set "RC=11"
    goto :finish
)
if not defined VCToolsInstallDir (
    echo ERROR: VsDevCmd did not export VCToolsInstallDir.
    set "RC=12"
    goto :finish
)
rem Prevent setuptools/distutils from trying to initialize Visual Studio again.
set "DISTUTILS_USE_SDK=1"
set "MSSdk=1"
echo VSINSTALLDIR=%VSINSTALLDIR%
echo VCINSTALLDIR=%VCINSTALLDIR%
echo VCToolsInstallDir=%VCToolsInstallDir%
where cl.exe
if errorlevel 1 (
    echo ERROR: cl.exe is not visible after VsDevCmd initialization.
    set "RC=13"
    goto :finish
)

rem PyTorch 2.5.1+cu121 needs a matching CUDA 12.x Toolkit for extension builds.
rem Prefer CUDA Toolkit 12.1 when installed, even if CUDA_PATH currently points to 13.x.
set "CUDA_V121=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
if exist "%CUDA_V121%\bin\nvcc.exe" (
    echo [INFO] Selecting CUDA Toolkit 12.1 to match PyTorch cu121...
    set "CUDA_HOME=%CUDA_V121%"
    set "CUDA_PATH=%CUDA_V121%"
    set "PATH=%CUDA_V121%\bin;%PATH%"
) else (
    echo [WARN] CUDA Toolkit 12.1 not found. The runner will check the detected Toolkit version.
)

rem Target the user's GTX 1650 (compute capability 7.5) and limit compile parallelism.
set "TORCH_CUDA_ARCH_LIST=7.5"
set "MAX_JOBS=2"
set "PYTHONUTF8=1"

echo [INFO] Downloading the pinned PowerShell runner with PowerShell TLS 1.2...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $out='%RUNNER_PS1%'; $urls=@('%RUNNER_URL%','https://github.com/YearOR365/RFS2_Prototype/raw/64be2f1072a35fb340369a617c05c177f51249a7d2303635f80adbb566ee4543/RUN_W16_10_E3_CUDA_VALIDATION.ps1'); foreach($u in $urls){ try { Invoke-WebRequest -UseBasicParsing -Uri $u -OutFile $out; if((Get-Item $out).Length -ge 1000){ exit 0 } } catch { Write-Host ('[WARN] GitHub download endpoint failed: '+$_.Exception.Message) }; Start-Sleep -Seconds 2 }; try { $api='https://api.github.com/repos/YearOR365/RFS2_Prototype/contents/RUN_W16_10_E3_CUDA_VALIDATION.ps1?ref=64be2f1072a35fb340369a617c05c177f51249a7d2303635f80adbb566ee4543'; $r=Invoke-RestMethod -Uri $api -Headers @{'User-Agent'='RFS2-E3-CUDA-Validator';'Accept'='application/vnd.github+json'}; $bytes=[Convert]::FromBase64String(($r.content -replace '\s','')); [IO.File]::WriteAllBytes($out,$bytes); if((Get-Item $out).Length -ge 1000){ exit 0 } } catch { Write-Host ('[WARN] GitHub API fallback failed: '+$_.Exception.Message) }; exit 1"
if errorlevel 1 (
    echo ERROR: All PowerShell runner download endpoints failed.
    set "RC=3"
    goto :finish
)

if not exist "%RUNNER_PS1%" (
    echo ERROR: Downloaded PowerShell runner was not created.
    set "RC=4"
    goto :finish
)

for %%F in ("%RUNNER_PS1%") do if %%~zF LSS 1000 (
    echo ERROR: Downloaded PowerShell runner is unexpectedly small.
    set "RC=5"
    goto :finish
)


echo [WARN] curl download failed. Switching to PowerShell TLS 1.2 and alternate GitHub endpoints...
if exist "%RUNNER_PS1%" del /q "%RUNNER_PS1%" >nul 2>&1

:ps_download
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $out='%RUNNER_PS1%'; $urls=@('%RUNNER_URL%','https://github.com/YearOR365/RFS2_Prototype/raw/64be2f1072a35fb340369a617c05c177f51249a7d2303635f80adbb566ee4543/RUN_W16_10_E3_CUDA_VALIDATION.ps1'); foreach($u in $urls){ try { Invoke-WebRequest -UseBasicParsing -Uri $u -OutFile $out; if((Get-Item $out).Length -ge 1000){ exit 0 } } catch { Write-Host ('[WARN] GitHub download endpoint failed: '+$_.Exception.Message) }; Start-Sleep -Seconds 2 }; try { $api='https://api.github.com/repos/YearOR365/RFS2_Prototype/contents/RUN_W16_10_E3_CUDA_VALIDATION.ps1?ref=64be2f1072a35fb340369a617c05c177f51249a7d2303635f80adbb566ee4543'; $r=Invoke-RestMethod -Uri $api -Headers @{'User-Agent'='RFS2-E3-CUDA-Validator';'Accept'='application/vnd.github+json'}; $bytes=[Convert]::FromBase64String(($r.content -replace '\s','')); [IO.File]::WriteAllBytes($out,$bytes); if((Get-Item $out).Length -ge 1000){ exit 0 } } catch { Write-Host ('[WARN] GitHub API fallback failed: '+$_.Exception.Message) }; exit 1"
if errorlevel 1 (
    echo ERROR: All runner download methods failed. Check GitHub/network access and rerun.
    set "RC=3"
    goto :finish
)

:download_check
if not exist "%RUNNER_PS1%" (
    echo ERROR: Downloaded PowerShell runner was not created.
    set "RC=4"
    goto :finish
)

for %%F in ("%RUNNER_PS1%") do if %%~zF LSS 1000 (
    echo ERROR: Downloaded PowerShell runner is unexpectedly small.
    set "RC=5"
    goto :finish
)

echo [INFO] Starting the freshly downloaded PowerShell runner...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%RUNNER_PS1%"
set "RC=%ERRORLEVEL%"

:finish
if exist "%RUNNER_PS1%" del /q "%RUNNER_PS1%" >nul 2>&1

if not "%RC%"=="0" (
    echo.
    echo ERROR: W16.10-E3 CUDA validation failed. Exit code %RC%.
    echo Read the log path printed above.
) else (
    echo.
    echo SUCCESS: W16.10-E3 CUDA validation completed.
)

echo.
pause
exit /b %RC%
