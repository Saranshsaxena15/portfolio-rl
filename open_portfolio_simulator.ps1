param(
    [switch]$NoOpen,
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Url = "http://127.0.0.1:$Port/frontend/index.html?v=simulator-20260520-4"
Set-Location $ProjectRoot

$existing = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue |
    Where-Object { $_.State -eq "Listen" } |
    Select-Object -First 1

if (-not $existing) {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if (-not $py) {
        throw "Python launcher 'py' was not found. Install Python or run: python -m http.server $Port"
    }

    Start-Process `
        -FilePath "py" `
        -ArgumentList @("-3.11", "-m", "http.server", "$Port", "--bind", "127.0.0.1") `
        -WorkingDirectory $ProjectRoot `
        -WindowStyle Hidden | Out-Null

    Start-Sleep -Seconds 1
}

Write-Host ""
Write-Host "Portfolio Strategy Simulator is ready:" -ForegroundColor Green
Write-Host $Url -ForegroundColor Cyan
Write-Host ""

if (-not $NoOpen) {
    Start-Process $Url
}
