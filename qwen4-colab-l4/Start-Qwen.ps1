param(
    [switch]$AttachOnly,
    [switch]$StockCuda,
    [ValidateRange(1, 180)]
    [int]$WaitMinutes = 30
)

$ErrorActionPreference = 'Stop'
$model = 'qwen4-35b-a3b-abliterated'
$provider = 'qwen-colab'
$profileName = 'qwen4-colab'
$endpoint = 'http://127.0.0.1:18101/v1'

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Install uv from https://docs.astral.sh/uv/getting-started/installation/, then reopen PowerShell.'
}
if (-not $AttachOnly -and -not (Get-Command omp -ErrorAction SilentlyContinue)) {
    throw 'Install Oh My Pi from https://github.com/can1357/oh-my-pi#install, or run this script with -AttachOnly for API access.'
}

$profileDir = Join-Path $HOME ".omp\profiles\$profileName\agent"
[void][IO.Directory]::CreateDirectory($profileDir)
$modelsFile = Join-Path $profileDir 'models.yml'
if (-not (Test-Path -LiteralPath $modelsFile)) {
    [IO.File]::Copy((Join-Path $PSScriptRoot 'qwen4-omp.example.yml'), $modelsFile)
    Write-Host "Created OMP profile: $profileName"
}

function Test-QwenReady {
    try {
        $response = Invoke-RestMethod "$endpoint/models" -TimeoutSec 8
        return $response.data.id -contains $model
    } catch {
        return $false
    }
}

if (-not (Test-QwenReady)) {
    & (Join-Path $PSScriptRoot 'Colab-Qwen.ps1') Attach -StockCuda:$StockCuda
    if ($LASTEXITCODE -ne 0) {
        throw 'Colab attach failed. Confirm that the same Google account has one connected L4 and retry.'
    }

    Write-Host 'Waiting for Qwen. A fresh L4 downloads the weights and builds its CUDA backend.'
    $deadline = [DateTime]::UtcNow.AddMinutes($WaitMinutes)
    $ready = $false
    do {
        Start-Sleep -Seconds 8
        $ready = Test-QwenReady
    } until ($ready -or [DateTime]::UtcNow -ge $deadline)
    if (-not $ready) {
        throw 'Qwen is still unavailable. Check /content/qwen4-l4/server.log in your Colab notebook, then rerun this script.'
    }
}

Write-Host "Qwen is ready at $endpoint. Use .\Colab-Qwen.ps1 Stop to release the L4 when finished."
if (-not $AttachOnly) {
    & omp --profile $profileName --model "$provider/$model"
    exit $LASTEXITCODE
}
