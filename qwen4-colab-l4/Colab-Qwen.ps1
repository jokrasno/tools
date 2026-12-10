param(
    [ValidateSet('Attach', 'Status', 'Reconnect', 'Stop')]
    [string]$Action = 'Attach',
    [switch]$Baseline,
    [switch]$CpuSampling,
    [switch]$StockCuda
)

$ErrorActionPreference = 'Stop'
$launcherArgs = @($Action)
if ($Baseline) {
    $launcherArgs += '--baseline'
}
if ($CpuSampling) {
    $launcherArgs += '--no-backend-sampling'
}
if ($StockCuda) {
    $launcherArgs += '--no-sparse-q4'
}
& uv run --no-project --python 3.13 --with 'google-colab-cli==0.8.1' python -B (Join-Path $PSScriptRoot 'qwen4-windows.py') @launcherArgs
exit $LASTEXITCODE
