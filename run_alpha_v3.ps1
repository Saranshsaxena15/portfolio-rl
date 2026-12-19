$ErrorActionPreference = "Stop"

<#
  run_alpha_v3.ps1 — Phase 6: Residual Alpha Engine
  ===================================================

  Runs the full walk-forward evaluation with the new residual momentum strategies:
    - Residual Alpha Tilt
    - Sparse Conviction Tilt
    - Residual Alpha Vol Target
    - Sparse Conv Vol Target

  Also runs all prior baselines for direct comparison.

  Outputs (in portfolio_rl\results\fair_oos\):
    tables\
      walk_forward_metrics.csv           — full metric table sorted by Sharpe
      residual_alpha_ic.csv              — IC by fold/split for residual alpha
      alpha_forecast_ic.csv              — IC for original alpha forecast
      pairwise_superiority_tests.csv     — Newey-West + bootstrap vs all baselines
      multiple_testing_by_baseline.json  — White Reality Check + SPA
      attribution_aggregate_summary.json — IC by horizon/feature, residual vs raw
      aggregate_attr_ic_by_horizon.csv   — Cross-fold average IC by horizon
      aggregate_attr_residual_vs_raw.csv — Cross-fold residual vs raw IC
      aggregate_attr_ic_by_feature.csv   — Cross-fold IC by feature
      aggregate_attr_turnover_attribution.csv
      key_claims.json
    plots\
      wf_cumulative_returns.png
      wf_drawdowns.png
      wf_metrics_bar.png
    alpha_v3_run.log                     — full run log

  Usage:
    .\run_alpha_v3.ps1                   # standard run
    .\run_alpha_v3.ps1 -AllowDownload    # re-download price data
    .\run_alpha_v3.ps1 -MaxFolds 3       # quick test on first 3 folds
#>

param(
    [switch] $AllowDownload,
    [int]    $MaxFolds = 0,
    [switch] $IncludeFlagship
)

function Invoke-LoggedCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string[]] $CommandParts,
        [Parameter(Mandatory = $true)]
        [string] $LogPath
    )
    "RUN: $($CommandParts -join ' ')" | Out-File -FilePath $LogPath -Append -Encoding utf8
    $Executable = $CommandParts[0]
    $Arguments  = $CommandParts[1..($CommandParts.Length - 1)]
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Executable @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0) {
        "FAILED with exit code ${LASTEXITCODE}: $($CommandParts -join ' ')" |
            Out-File -FilePath $LogPath -Append -Encoding utf8
        exit $LASTEXITCODE
    }
}

$Root      = Split-Path -Parent $MyInvocation.MyCommand.Path
$ResultDir = Join-Path $Root "portfolio_rl\results\fair_oos"
$LogPath   = Join-Path $ResultDir "alpha_v3_run.log"

if (-not (Test-Path $ResultDir)) {
    New-Item -ItemType Directory -Path $ResultDir -Force | Out-Null
}

"============================================================"     | Out-File -FilePath $LogPath -Encoding utf8
"Phase 6 — Residual Alpha Engine run started: $(Get-Date -Format o)" | Out-File -FilePath $LogPath -Append -Encoding utf8
"Root: $Root"                                                       | Out-File -FilePath $LogPath -Append -Encoding utf8
"============================================================"     | Out-File -FilePath $LogPath -Append -Encoding utf8

# ----------------------------------------------------------------
# Build evaluate_oos.py argument list
# ----------------------------------------------------------------
$EvalArgs = @("py", "-3.11", "portfolio_rl\evaluate_oos.py")
if ($AllowDownload)  { $EvalArgs += "--allow-download" }
if ($MaxFolds -gt 0) { $EvalArgs += "--max-folds"; $EvalArgs += "$MaxFolds" }
if ($IncludeFlagship){ $EvalArgs += "--include-flagship" }

"--- Main walk-forward evaluation ---" | Out-File -FilePath $LogPath -Append -Encoding utf8
Invoke-LoggedCommand -CommandParts $EvalArgs -LogPath $LogPath

# ----------------------------------------------------------------
# Publication reports
# ----------------------------------------------------------------
"--- Publication comparison reports ---" | Out-File -FilePath $LogPath -Append -Encoding utf8
Invoke-LoggedCommand -CommandParts @("py", "-3.11", "portfolio_rl\publication_compare.py")   -LogPath $LogPath
Invoke-LoggedCommand -CommandParts @("py", "-3.11", "portfolio_rl\publication_baseline_tests.py") -LogPath $LogPath

# ----------------------------------------------------------------
# Print summary to console
# ----------------------------------------------------------------
$MetricsFile = Join-Path $ResultDir "tables\walk_forward_metrics.csv"
if (Test-Path $MetricsFile) {
    ""
    "====== WALK-FORWARD METRICS SUMMARY (top 12 by Sharpe) ======"
    $metrics = Import-Csv $MetricsFile
    $metrics |
        Where-Object { $_.Strategy -ne "" } |
        Sort-Object { [double]$_.Sharpe } -Descending |
        Select-Object -First 12 |
        Format-Table -Property Strategy, CAGR, Sharpe, "Max Drawdown", "Avg Turnover", "Turnover Adjusted Sharpe" -AutoSize
}

$ResICFile = Join-Path $ResultDir "tables\residual_alpha_ic.csv"
if (Test-Path $ResICFile) {
    ""
    "====== RESIDUAL ALPHA IC BY FOLD/SPLIT (Test only) ======"
    Import-Csv $ResICFile |
        Where-Object { $_.Split -eq "Test" } |
        Format-Table -Property Fold, Split, "IC Mean", "IC IR", "IC Positive Fraction" -AutoSize
}

$AttrSumFile = Join-Path $ResultDir "tables\attribution_aggregate_summary.json"
if (Test-Path $AttrSumFile) {
    ""
    "====== ATTRIBUTION SUMMARY ======"
    Get-Content $AttrSumFile | Write-Output
}

$ResVsRawFile = Join-Path $ResultDir "tables\aggregate_attr_residual_vs_raw.csv"
if (Test-Path $ResVsRawFile) {
    ""
    "====== RESIDUAL VS RAW IC COMPARISON (averaged across folds) ======"
    Import-Csv $ResVsRawFile | Format-Table -AutoSize
}

$HorizonFile = Join-Path $ResultDir "tables\aggregate_attr_ic_by_horizon.csv"
if (Test-Path $HorizonFile) {
    ""
    "====== IC BY HORIZON (averaged across folds) ======"
    Import-Csv $HorizonFile | Format-Table -AutoSize
}

""
"============================================================"
"Phase 6 run completed: $(Get-Date -Format o)"
"Results: $ResultDir"
"Log:     $LogPath"
"============================================================"

"============================================================"     | Out-File -FilePath $LogPath -Append -Encoding utf8
"Phase 6 run completed: $(Get-Date -Format o)"                    | Out-File -FilePath $LogPath -Append -Encoding utf8
"============================================================"     | Out-File -FilePath $LogPath -Append -Encoding utf8
