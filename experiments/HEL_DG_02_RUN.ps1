param(
    [int]$Epochs = 3,
    [int]$Workers = 8,
    [string]$DataDir = "experiments\hel_fractal_01\data",
    [string]$OutputDir = "experiments\hel_dynamic_growth_02",
    [string]$Resume = ""
)

$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
$Config = Join-Path $Repo "experiments\HEL_DG_02_GROWTH.json"
$Dataset = Join-Path $Repo $DataDir
$RunDir = Join-Path $Repo $OutputDir
$LogPath = Join-Path $RunDir "training.log"

if (-not (Test-Path $Python -PathType Leaf)) {
    throw "Python environment not found: $Python"
}
if (-not (Test-Path $Config -PathType Leaf)) {
    throw "Growth config not found: $Config"
}
if (-not (Test-Path $Dataset -PathType Container)) {
    throw "Dataset directory not found: $Dataset"
}
if ($Epochs -le 0) {
    throw "Epochs must be positive."
}
if ($Workers -lt 1 -or $Workers -gt 8) {
    throw "Workers must be between 1 and 8."
}
if ($Resume -and -not (Test-Path (Join-Path $Repo $Resume) -PathType Leaf)) {
    throw "Resume checkpoint not found: $(Join-Path $Repo $Resume)"
}

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Set-Location $Repo

$Arguments = @(
    "-u",
    "-m",
    "experiments.HEL_DG_02_TRAIN",
    "--config",
    $Config,
    "--data-dir",
    $Dataset,
    "--output-dir",
    $RunDir,
    "--epochs",
    [string]$Epochs,
    "--workers",
    [string]$Workers
)
if ($Resume) {
    $Arguments += @("--resume", (Join-Path $Repo $Resume))
}

Write-Host "Starting HEL Fractal Dynamic Growth 0.2 Multi-Process Executor"
Write-Host "Workers: $Workers (maximum 8)"
Write-Host "Executor: isolated worker graphs + one canonical reducer"
Write-Host "RFS2: canonical HEL graph is checkpointed as an RFS2 tensor artifact"
Write-Host "Python: $Python"
Write-Host "Dataset: $Dataset"
Write-Host "Epochs: $Epochs"
Write-Host "Output: $RunDir"
Write-Host "Log: $LogPath"

& $Python @Arguments *> $LogPath
$ExitCode = $LASTEXITCODE

if ($ExitCode -ne 0) {
    Write-Host "Training exited with code $ExitCode. Review $LogPath" -ForegroundColor Red
} else {
    Write-Host "Training completed. Checkpoint: $(Join-Path $RunDir 'latest.rfs2')"
    Write-Host "Family Graph: $(Join-Path $RunDir 'latest.family.json')"
}

return
