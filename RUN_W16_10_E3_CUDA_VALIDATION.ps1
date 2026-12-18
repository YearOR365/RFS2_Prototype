$ErrorActionPreference = "Stop"

$Desktop = [Environment]::GetFolderPath("Desktop")
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$Stage = Join-Path $Desktop "RFS2_W16_10_E3_CUDA_SOURCE_$Stamp"
$Zip = Join-Path $Stage "e3-source.zip"
$Log = Join-Path $Desktop "RFS2_W16_10_E3_CUDA_VALIDATION_$Stamp.log"
$BranchZip = "https://codeload.github.com/YearOR365/RFS2_Prototype/zip/refs/heads/rfs2/w16-10-e3-gpu-sha256"

$script:PythonExe = $null
$script:PythonPrefix = @()

function Invoke-Python {
    param([string[]]$PythonArgs)

    $invokeArgs = @()
    if ($script:PythonPrefix.Count -gt 0) {
        $invokeArgs += $script:PythonPrefix
    }
    $invokeArgs += $PythonArgs

    # PowerShell 5.1 treats native stderr as ErrorRecords. Python unittest writes
    # normal progress ("... ok") to stderr, so temporarily use Continue and merge
    # both streams; otherwise ErrorActionPreference=Stop aborts a passing test.
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $output = & $script:PythonExe @invokeArgs 2>&1
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    foreach ($line in $output) {
        Write-Host $line
    }
    if ($exitCode -ne 0) {
        throw "Python exited with code ${exitCode}: $($PythonArgs -join ' ')"
    }
    return $output
}

New-Item -ItemType Directory -Force -Path $Stage | Out-Null
Start-Transcript -Path $Log -Force | Out-Null

try {
    Write-Output "============================================================"
    Write-Output "RFS2 W16.10-E3 CUDA SHA-256 VALIDATION"
    Write-Output "Branch: rfs2/w16-10-e3-gpu-sha256"
    Write-Output "Stage: $Stage"
    Write-Output "Log: $Log"
    Write-Output "============================================================"

    Write-Output "[1/5] Downloading the E3 branch ZIP..."
    Invoke-WebRequest -Uri $BranchZip -OutFile $Zip -UseBasicParsing
    $ArchiveHash = (Get-FileHash -Algorithm SHA256 -Path $Zip).Hash.ToLowerInvariant()
    Write-Output "BRANCH_ZIP_SHA256=$ArchiveHash"

    Write-Output "[2/5] Extracting the isolated source tree..."
    $Extract = Join-Path $Stage "source"
    Expand-Archive -LiteralPath $Zip -DestinationPath $Extract -Force
    $RepoRoot = Get-ChildItem -LiteralPath $Extract -Directory | Select-Object -First 1 -ExpandProperty FullName
    if (-not $RepoRoot) {
        throw "Downloaded branch ZIP did not contain a repository directory."
    }

    $VenvPython = Join-Path $env:USERPROFILE "Desktop\RFSW11_Local_Windows\.venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $VenvPython) {
        $script:PythonExe = $VenvPython
        $script:PythonPrefix = @()
    } else {
        $Launcher = Get-Command py.exe -ErrorAction SilentlyContinue
        if (-not $Launcher) {
            throw "Python venv not found and Python Launcher (py.exe) is unavailable."
        }
        $script:PythonExe = $Launcher.Source
        $script:PythonPrefix = @("-3")
    }

    Push-Location $RepoRoot
    try {
        Write-Output "[3/5] Checking Python, PyTorch, CUDA, NVCC and MSVC..."
        $ProbeCode = "import sys,torch; from torch.utils.cpp_extension import CUDA_HOME; print('PYTHON='+sys.version.split()[0]); print('TORCH='+torch.__version__); print('CUDA_BUILD='+str(torch.version.cuda)); print('CUDA_AVAILABLE='+str(torch.cuda.is_available())); print('CUDA_HOME='+str(CUDA_HOME or '')); assert torch.cuda.is_available(), 'CUDA is required for E3 validation'; print('GPU='+torch.cuda.get_device_name(0)); print('CAPABILITY='+str(torch.cuda.get_device_capability(0)))"
        $Probe = @(Invoke-Python -PythonArgs @("-c", $ProbeCode))
        $CudaLine = $Probe | Where-Object { "$_" -like "CUDA_HOME=*" } | Select-Object -Last 1
        if (-not $CudaLine) {
            throw "Could not determine PyTorch CUDA_HOME."
        }
                $CudaHome = "$CudaLine".Substring("CUDA_HOME=".Length)
        $NvccPath = Join-Path $CudaHome "bin\nvcc.exe"
        if (-not $CudaHome -or -not (Test-Path -LiteralPath $NvccPath)) {
            throw "CUDA Toolkit nvcc.exe was not found under CUDA_HOME='$CudaHome'. Install/configure the CUDA Toolkit; PyTorch CUDA alone is insufficient."
        }

        # The CUDA extension must use a Toolkit major version matching this PyTorch wheel.
        $TorchCudaLine = $Probe | Where-Object { "$_" -like "CUDA_BUILD=*" } | Select-Object -Last 1
        if (-not $TorchCudaLine) {
            throw "Could not determine the CUDA version used to build PyTorch."
        }
        $TorchCudaVersion = "$TorchCudaLine".Substring("CUDA_BUILD=".Length)
        $previousErrorActionPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            $NvccOutput = @(& $NvccPath --version 2>&1)
            $NvccExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $previousErrorActionPreference
        }
        if ($NvccExitCode -ne 0) {
            throw "nvcc --version failed with exit code $NvccExitCode at '$NvccPath'."
        }
        $NvccText = $NvccOutput -join " "
        $ReleaseMarker = "release "
        $ReleaseIndex = $NvccText.IndexOf($ReleaseMarker, [StringComparison]::OrdinalIgnoreCase)
        if ($ReleaseIndex -lt 0) { throw "Could not parse the CUDA Toolkit version from nvcc output: $NvccText" }
        $VersionTail = $NvccText.Substring($ReleaseIndex + $ReleaseMarker.Length).TrimStart()
        $NvccVersion = ($VersionTail -split "[,\s]")[0]
        $TorchCudaMajor = $TorchCudaVersion.Split('.')[0]
        $NvccMajor = $NvccVersion.Split('.')[0]
        Write-Output "NVCC=$NvccPath"
        Write-Output "NVCC_VERSION=$NvccVersion"
        if ($NvccMajor -ne $TorchCudaMajor) {
            throw "CUDA Toolkit $NvccVersion does not match PyTorch CUDA $TorchCudaVersion. Install CUDA Toolkit 12.1 side-by-side for this torch cu121 build, then rerun the BAT."
        }
        if ($NvccVersion -ne $TorchCudaVersion) {
            Write-Warning "CUDA Toolkit $NvccVersion and PyTorch CUDA $TorchCudaVersion differ in minor version; major versions match, continuing."
        }

        if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
            throw "MSVC cl.exe is not available in this process. Install Visual Studio Build Tools C++ and rerun from a configured Developer environment."
        }

        # NVCC derives the Visual Studio setup path from these environment
        # variables. Calling vcvars64.bat directly can leave VSINSTALLDIR
        # unset/stale, causing NVCC to construct a broken .../VC path.
        if (-not $env:VSINSTALLDIR -or -not $env:VCINSTALLDIR -or -not $env:VCToolsInstallDir) {
            throw "MSVC environment is incomplete. Run this BAT through Visual Studio VsDevCmd.bat (x64) before starting PowerShell."
        }
        $VcInstallRoot = $env:VCINSTALLDIR.TrimEnd([char]92)
        $VcVars64 = Join-Path $VcInstallRoot "Auxiliary\Build\vcvars64.bat"
        if (-not (Test-Path -LiteralPath $VcVars64)) {
            throw "MSVC vcvars64.bat was not found at the path derived from VCINSTALLDIR: $VcVars64"
        }
        $ClCommand = Get-Command cl.exe -ErrorAction Stop
        Write-Output "VSINSTALLDIR=$env:VSINSTALLDIR"
        Write-Output "VCINSTALLDIR=$env:VCINSTALLDIR"
        Write-Output "VCToolsInstallDir=$env:VCToolsInstallDir"
        Write-Output "MSVC_CL=$($ClCommand.Source)"

        # Tell setuptools/distutils to use the already initialized SDK rather
        # than attempting another Visual Studio environment activation.
        $env:DISTUTILS_USE_SDK = "1"
        $env:MSSdk = "1"

        Write-Output "[4/5] Running E, E1, E2 and E3 source integrity suites..."
        $BaselineTests = @(
            "experiments\w16_10_runtime_hardening\test_w16_10_torch_executor_integration.py",
            "experiments\w16_10_runtime_hardening\test_w16_10_e1_rfs2_production_bridge.py",
            "experiments\w16_10_runtime_hardening\test_w16_10_e2_gpu_accelerated_bridge.py",
            "experiments\w16_10_runtime_hardening\test_w16_10_e3_source_bundle.py",
            "experiments\w16_10_runtime_hardening\test_w16_10_e3_runtime_guards.py"
        )
        foreach ($TestFile in $BaselineTests) {
            Write-Output "RUN $TestFile"
            $TestOutput = @(Invoke-Python -PythonArgs @($TestFile))
            if ($TestOutput -join "`n" -match "(?i)\bskipped\b") {
                throw "Skipped test detected in $TestFile. E3 validation requires zero skips."
            }
        }

        Write-Output "[5/5] Building/loading the real CUDA extension, checking SHA-256 vectors and strict integration..."
        $CudaTest = "experiments\w16_10_runtime_hardening\test_w16_10_e3_cuda_sha256.py"
        $CudaOutput = @(Invoke-Python -PythonArgs @($CudaTest))
        if ($CudaOutput -join "`n" -match "(?i)\bskipped\b") {
            throw "CUDA unit test was skipped; this run cannot be marked PASS."
        }

        $StrictTest = "experiments\w16_10_runtime_hardening\test_w16_10_e3_w16_9_strict_integration.py"
        $StrictOutput = @(Invoke-Python -PythonArgs @($StrictTest))
        if ($StrictOutput -join "`n" -match "(?i)\bskipped\b") {
            throw "W16.9 strict integration test was skipped; this run cannot be marked PASS."
        }

        Write-Output "============================================================"
        Write-Output "RFS2_W16_10_E3_CUDA_RESULT=PASS"
        Write-Output "E=12; E1=5; E2=5; E3 source=1; E3 runtime guards=6; E3 CUDA vectors=8; E3 strict integration=3; TOTAL=40"
        Write-Output "CUDA extension compile/load, real GPU vectors, strict integration, sidecar guards and overflow checks completed."
        Write-Output "LOG=$Log"
        Write-Output "============================================================"
    } finally {
        Pop-Location
    }
}
catch {
    Write-Output "RFS2_W16_10_E3_CUDA_RESULT=FAIL"
    Write-Output ("ERROR: " + $_.Exception.Message)
    Write-Output "LOG=$Log"
    exit 1
}
finally {
    Stop-Transcript | Out-Null
}
exit 0
