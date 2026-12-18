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

    $output = & $script:PythonExe @invokeArgs 2>&1
    $exitCode = $LASTEXITCODE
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
        if (-not $CudaHome -or -not (Test-Path -LiteralPath (Join-Path $CudaHome "bin\nvcc.exe"))) {
            throw "CUDA Toolkit nvcc.exe was not found under CUDA_HOME='$CudaHome'. Install/configure the CUDA Toolkit; PyTorch CUDA alone is insufficient."
        }
        if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
            throw "MSVC cl.exe is not available in this process. Install Visual Studio Build Tools C++ and rerun from a configured Developer environment."
        }

        Write-Output "[4/5] Running E, E1, E2 and E3 source integrity suites..."
        $BaselineTests = @(
            "experiments\w16_10_runtime_hardening\test_w16_10_torch_executor_integration.py",
            "experiments\w16_10_runtime_hardening\test_w16_10_e1_rfs2_production_bridge.py",
            "experiments\w16_10_runtime_hardening\test_w16_10_e2_gpu_accelerated_bridge.py",
            "experiments\w16_10_runtime_hardening\test_w16_10_e3_source_bundle.py"
        )
        foreach ($TestFile in $BaselineTests) {
            Write-Output "RUN $TestFile"
            $TestOutput = @(Invoke-Python -PythonArgs @($TestFile))
            if ($TestOutput -match "\bskipped\b") {
                throw "Skipped test detected in $TestFile. E3 validation requires zero skips."
            }
        }

        Write-Output "[5/5] Building/loading the real CUDA extension, checking SHA-256 vectors and strict integration..."
        $CudaTest = "experiments\w16_10_runtime_hardening\test_w16_10_e3_cuda_sha256.py"
        $CudaOutput = @(Invoke-Python -PythonArgs @($CudaTest))
        if ($CudaOutput -match "\bskipped\b") {
            throw "CUDA unit test was skipped; this run cannot be marked PASS."
        }

        $StrictTest = "experiments\w16_10_runtime_hardening\test_w16_10_e3_w16_9_strict_integration.py"
        $StrictOutput = @(Invoke-Python -PythonArgs @($StrictTest))
        if ($StrictOutput -match "\bskipped\b") {
            throw "W16.9 strict integration test was skipped; this run cannot be marked PASS."
        }

        Write-Output "============================================================"
        Write-Output "RFS2_W16_10_E3_CUDA_RESULT=PASS"
        Write-Output "E=12 tests expected; E1=5; E2=5; E3 source=1; E3 CUDA vectors=8; E3 W16.9 strict integration=1"
        Write-Output "CUDA extension compile/load and real GPU vectors completed."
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
