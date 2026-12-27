param(
    [int]$Epochs = 3,
    [string]$DataDir = "experiments\hel_fractal_01\data",
    [string]$OutputDir = "experiments\hel_dynamic_growth",
    [string]$Resume = ""
)

$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
$Config = Join-Path $Repo "experiments\HEL_DG_01_GROWTH.json"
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
if ($Resume -and -not (Test-Path (Join-Path $Repo $Resume) -PathType Leaf)) {
    throw "Resume checkpoint not found: $(Join-Path $Repo $Resume)"
}

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Set-Location $Repo

$Arguments = @(
    "-u",
    "-m",
    "experiments.HEL_DG_01_TRAIN",
    "--config",
    $Config,
    "--data-dir",
    $Dataset,
    "--output-dir",
    $RunDir,
    "--epochs",
    [string]$Epochs
)
if ($Resume) {
    $Arguments += @("--resume", (Join-Path $Repo $Resume))
}

Write-Host "Starting HEL Fractal Dynamic Growth 0.1"
Write-Host "Executor: variable-domain graph on CPU"
Write-Host "No global width, fixed layer count, vocabulary, or context window."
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
