$ErrorActionPreference = "Stop"

function Invoke-LoggedCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string[]] $CommandParts,
        [Parameter(Mandatory = $true)]
        [string] $LogPath
    )
    "RUN: $($CommandParts -join ' ')" | Out-File -FilePath $LogPath -Append -Encoding utf8
    $Executable = $CommandParts[0]
    $Arguments = $CommandParts[1..($CommandParts.Length - 1)]
    $PreviousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Executable @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
    $ErrorActionPreference = $PreviousErrorActionPreference
    if ($LASTEXITCODE -ne 0) {
        "FAILED with exit code ${LASTEXITCODE}: $($CommandParts -join ' ')" | Out-File -FilePath $LogPath -Append -Encoding utf8
        exit $LASTEXITCODE
    }
}

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$ResultDir = Join-Path $Root "portfolio_rl\results\fair_oos"
$LogPath = Join-Path $ResultDir "research_v2_full_run.log"

"============================================================" | Out-File -FilePath $LogPath -Encoding utf8
"Research V2 full run started: $(Get-Date -Format o)" | Out-File -FilePath $LogPath -Append -Encoding utf8
"Root: $Root" | Out-File -FilePath $LogPath -Append -Encoding utf8
"Command: py -3.11 portfolio_rl\evaluate_oos.py --include-flagship" | Out-File -FilePath $LogPath -Append -Encoding utf8
"============================================================" | Out-File -FilePath $LogPath -Append -Encoding utf8

Invoke-LoggedCommand -CommandParts @("py", "-3.11", "portfolio_rl\evaluate_oos.py", "--include-flagship") -LogPath $LogPath

"============================================================" | Out-File -FilePath $LogPath -Append -Encoding utf8
"Generating publication comparison reports: $(Get-Date -Format o)" | Out-File -FilePath $LogPath -Append -Encoding utf8
"============================================================" | Out-File -FilePath $LogPath -Append -Encoding utf8

Invoke-LoggedCommand -CommandParts @("py", "-3.11", "portfolio_rl\publication_compare.py") -LogPath $LogPath
Invoke-LoggedCommand -CommandParts @("py", "-3.11", "portfolio_rl\publication_baseline_tests.py") -LogPath $LogPath
Invoke-LoggedCommand -CommandParts @("py", "-3.11", "portfolio_rl\research_v2_ablation_manifest.py") -LogPath $LogPath

"============================================================" | Out-File -FilePath $LogPath -Append -Encoding utf8
"Research V2 full run completed: $(Get-Date -Format o)" | Out-File -FilePath $LogPath -Append -Encoding utf8
"============================================================" | Out-File -FilePath $LogPath -Append -Encoding utf8
