param(
    [int]$Steps = 50000,
    [string]$DataDir = "experiments\hel_fractal_01\data",
    [string]$OutputDir = "experiments\hel_fractal_02\checkpoints",
    [string]$Resume = ""
)

$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
$RunDir = Join-Path $Repo "experiments\hel_fractal_02"
$LogPath = Join-Path $RunDir "training.log"

if (-not (Test-Path $Python -PathType Leaf)) {
    throw "Python environment not found: $Python"
}
if (-not (Test-Path (Join-Path $Repo $DataDir) -PathType Container)) {
    throw "Byte dataset not found: $(Join-Path $Repo $DataDir)"
}
if ($Resume -and -not (Test-Path (Join-Path $Repo $Resume) -PathType Leaf)) {
    throw "Resume checkpoint not found: $(Join-Path $Repo $Resume)"
}

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Set-Location $Repo

$Arguments = @(
    "-u",
    "-m",
    "experiments.HEL_FRACTAL_02_200M_TRAIN",
    "--config",
    "experiments\HEL_FRACTAL_02_200M_GTX1650.json",
    "--data-dir",
    $DataDir,
    "--steps",
    [string]$Steps,
    "--output-dir",
    $OutputDir
)
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}

Write-Host "Starting HEL Fractal 0.2 training"
Write-Host "Python: $Python"
Write-Host "Data: $DataDir"
Write-Host "Steps: $Steps"
if ($Resume) { Write-Host "Resume: $Resume" }
Write-Host "Log: $LogPath"

& $Python @Arguments *> $LogPath

$ExitCode = $LASTEXITCODE
if ($ExitCode -ne 0) {
    Write-Host "Training exited with code $ExitCode. Review $LogPath" -ForegroundColor Red
} else {
    Write-Host "Training completed. Checkpoints: $OutputDir"
}
exit $ExitCode
