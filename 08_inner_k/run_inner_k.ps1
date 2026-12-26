<#
.SYNOPSIS
  Step 05 with k chosen in the inner CV + L2 logistic regression. Touches no existing code or result.

.DESCRIPTION
  Run in PowerShell from the repository root:
      powershell -ExecutionPolicy Bypass -File 08_inner_k\run_inner_k.ps1
  Only some models:
      powershell -ExecutionPolicy Bypass -File 08_inner_k\run_inner_k.ps1 -Models lr,svm
  Only the comparison (after a finished run):
      powershell -ExecutionPolicy Bypass -File 08_inner_k\run_inner_k.ps1 -CompareOnly

  Input : data\calibration_norm\features_4s_50_calnorm_center\all_multimodal_features.tsv
  Output: 08_inner_k\step05_center_innerk\  (splits, results incl. k_choice.csv)
          08_inner_k\comparison_innerk.csv
  Logs  : 08_inner_k\logs\
#>
param(
    [string[]]$Models = @('lr', 'svm', 'xgb', 'knn', 'nb'),
    [string]$Features = 'data\calibration_norm\features_4s_50_calnorm_center\all_multimodal_features.tsv',
    [string]$Output = '08_inner_k\step05_center_innerk',
    [switch]$CompareOnly
)

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$Here   = $PSScriptRoot
$Root   = Split-Path -Parent $Here
$Py     = Join-Path $Root 'venv\Scripts\python.exe'
$LogDir = Join-Path $Here 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
if (-not (Test-Path $Py)) { Write-Host "Python venv not found at $Py" -ForegroundColor Red; exit 1 }

# joblib workers must be able to import inner_k_selector and fold_selection
$env:PYTHONPATH = (Join-Path $Root '08_inner_k') + ';' + (Join-Path $Root '05_models')

function Invoke-Py([string]$Name, [string[]]$PyArgs) {
    $log = Join-Path $LogDir ($Name + '.log')
    if (Test-Path $log) { Remove-Item $log }
    Write-Host ('  -> python {0}' -f ($PyArgs -join ' '))
    Write-Host ('     log: {0}' -f $log) -ForegroundColor DarkGray
    Push-Location $Root
    try {
        & $Py @PyArgs 2>&1 | ForEach-Object {
            $line = "$_"; Write-Host $line
            Add-Content -Path $log -Value $line -Encoding UTF8
        }
        $code = $LASTEXITCODE
    } finally { Pop-Location }
    if ($code -ne 0) { throw "'$Name' failed (exit code $code). See $log" }
}

$t0 = Get-Date
try {
    if (-not $CompareOnly) {
        $feat = Join-Path $Root $Features
        if (-not (Test-Path $feat)) { throw "Missing $feat - run 07_calibration_norm stages 1-3 first." }
        Invoke-Py 'inner_k_step05' (@('08_inner_k\run_inner_k.py', '--features', $feat,
                                      '--output', (Join-Path $Root $Output), '--models') + $Models)
    }
    Invoke-Py 'inner_k_compare' @('08_inner_k\compare_inner_k.py', '--innerk', (Join-Path (Join-Path $Root $Output) 'results'))
    $dt = (Get-Date) - $t0
    Write-Host ''; Write-Host ('Done in {0:hh}h {0:mm}m.' -f $dt) -ForegroundColor Green
}
catch { Write-Host ''; Write-Host "STOPPED: $_" -ForegroundColor Red; exit 1 }
