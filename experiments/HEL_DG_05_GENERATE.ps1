param(
    [Parameter(Mandatory = $true)]
    [string]$Prompt,

    [ValidateSet("ru", "en", "zh")]
    [string]$Language = "ru",

    [ValidateRange(1, 512)]
    [int]$MaxTokens = 40,

    [ValidateRange(1, 128)]
    [int]$TopK = 20,

    [ValidateRange(0.05, 3.0)]
    [double]$Temperature = 0.8,

    [ValidateRange(0.0, 4.0)]
    [double]$ContextStrength = 0.25,

    [int]$Seed = 42,

    [string]$Database = "experiments\hel_dynamic_growth_04\domain_graph.sqlite3"
)

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Repo ".venv-hel311\Scripts\python.exe"

if (-not (Test-Path $Python -PathType Leaf)) {
    throw "Python environment not found: $Python"
}

if ([System.IO.Path]::IsPathRooted($Database)) {
    $DatabasePath = $Database
} else {
    $DatabasePath = Join-Path $Repo $Database
}

if (-not (Test-Path $DatabasePath -PathType Leaf)) {
    throw "HEL graph database not found: $DatabasePath"
}

Set-Location $Repo

$TemperatureText = $Temperature.ToString([System.Globalization.CultureInfo]::InvariantCulture)
$ContextStrengthText = $ContextStrength.ToString([System.Globalization.CultureInfo]::InvariantCulture)

$Arguments = @(
    "-u",
    "-m",
    "experiments.HEL_DG_05_GENERATOR",
    "--database", $DatabasePath,
    "--language", $Language,
    "--prompt", $Prompt,
    "--max-tokens", [string]$MaxTokens,
    "--top-k", [string]$TopK,
    "--temperature", $TemperatureText,
    "--context-strength", $ContextStrengthText,
    "--seed", [string]$Seed
)

& $Python @Arguments
$ExitCode = $LASTEXITCODE

if ($ExitCode -ne 0) {
    throw "HEL graph generation exited with code $ExitCode."
}
