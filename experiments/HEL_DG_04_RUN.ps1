param(
    [int]$Epochs = 3,
    [string]$Workers = "auto",
    [string]$DataDir = "experiments\hel_fractal_01\data",
    [string]$OutputDir = "experiments\hel_dynamic_growth_04",
    [string]$Resume = ""
)

$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
$Config = Join-Path $Repo "experiments\HEL_DG_04_GROWTH.json"
$Dataset = Join-Path $Repo $DataDir
$RunDir = Join-Path $Repo $OutputDir
$LogPath = Join-Path $RunDir "training.log"

if (-not (Test-Path $Python -PathType Leaf)) {
    throw "Python environment not found: $Python"
}
if (-not (Test-Path $Config -PathType Leaf)) {
    throw "Resource config not found: $Config"
}
if (-not (Test-Path $Dataset -PathType Container)) {
    throw "Dataset directory not found: $Dataset"
}
if ($Epochs -le 0) {
    throw "Epochs must be positive."
}
if ($Workers -ne "auto") {
    $WorkerCount = 0
    if (-not [int]::TryParse($Workers, [ref]$WorkerCount) -or $WorkerCount -le 0 -or $WorkerCount -gt 64) {
        throw "Workers must be 'auto' or an integer between 1 and 64."
    }
}

$ResumePath = ""
if ($Resume) {
    if ([System.IO.Path]::IsPathRooted($Resume)) {
        $ResumePath = $Resume
    } else {
        $ResumePath = Join-Path $Repo $Resume
    }
    if (-not (Test-Path $ResumePath -PathType Leaf)) {
        throw "Resume checkpoint not found: $ResumePath"
    }
}

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Set-Location $Repo

$Arguments = @(
    "-u",
    "-m",
    "experiments.HEL_DG_04_TRAIN",
    "--config",
    $Config,
    "--data-dir",
    $Dataset,
    "--output-dir",
    $RunDir,
    "--epochs",
    [string]$Epochs,
    "--workers",
    $Workers
)
if ($ResumePath) {
    $Arguments += @("--resume", $ResumePath)
}

Write-Host "Starting HEL Fractal Dynamic Growth 0.4 Adaptive Resource Executor"
Write-Host "Resource ceiling: up to 75% of current idle CPU, available RAM and free CUDA VRAM"
Write-Host "Workers: $Workers (automatically reduced by live CPU/RAM limits)"
Write-Host "GPU role: CUDA sparse relation-gradient chunks; CPU remains canonical graph backend"
Write-Host "Python: $Python"
Write-Host "Dataset: $Dataset"
Write-Host "Epoch target: $Epochs"
Write-Host "Resume: $ResumePath"
Write-Host "Output: $RunDir"
Write-Host "Log: $LogPath"

& $Python @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
$ExitCode = $LASTEXITCODE

if ($ExitCode -ne 0) {
    Write-Host "Training exited with code $ExitCode. Review $LogPath" -ForegroundColor Red
} else {
    Write-Host "Training completed. Checkpoint: $(Join-Path $RunDir 'latest.rfs2')"
}

return
