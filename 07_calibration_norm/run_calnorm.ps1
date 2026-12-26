<#
.SYNOPSIS
  Resting-calibration normalisation test (proposal 1). Touches no existing code or result.

.DESCRIPTION
  Run in PowerShell from the repository root:
      powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_calnorm.ps1
  Quick check first (fast ML models only, ~1-2 h):
      powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_calnorm.ps1 -Quick
  Resume from a stage:
      powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_calnorm.ps1 -From 4

  Stages
    1  ET re-processing keeping the calibration   -> data\calibration_norm\processed_et_calibration
    2  Calibration features (EO minute; EC for QC) -> data\calibration_norm\calibration_features
    3  Normalised feature matrices (center, zscore) -> data\calibration_norm\features_4s_50_calnorm_*
    4  Step 05 on the PRIMARY mode (center), unmodified run_step05.py
                                                  -> 07_calibration_norm\step05_center
    5  Step 05 on the sensitivity mode (zscore), only with -WithZscore
    6  Comparison with the original results       -> 07_calibration_norm\comparison_*.csv

  Logs: 07_calibration_norm\logs\<stage>.log
#>
param(
    [int]$From = 1,
    [int]$To = 6,
    [int]$Workers = 4,
    [switch]$Quick,          # stages 4-5: svm, xgb, knn, nb only (no RF, no DL)
    [switch]$WithZscore      # also run stage 5
)

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$Here   = $PSScriptRoot
$Root   = Split-Path -Parent $Here
$Py     = Join-Path $Root 'venv\Scripts\python.exe'
$S05    = Join-Path $Root '05_models'
$LogDir = Join-Path $Here 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
if (-not (Test-Path $Py)) { Write-Host "Python venv not found at $Py" -ForegroundColor Red; exit 1 }

# Windows: torch/OpenMP can abort the interpreter AFTER all outputs are written
# (exit code -1073740791 = 0xC0000409).  Accepted only if the log shows the run
# reached its final summary.
$CrashAtExit = -1073740791

function Invoke-Py {
    param([string]$Name, [string]$WorkDir, [string[]]$PyArgs, [string]$DoneMarker = '')
    $log = Join-Path $LogDir ($Name + '.log')
    if (Test-Path $log) { Remove-Item $log }
    Write-Host ('  -> python {0}' -f ($PyArgs -join ' '))
    Write-Host ('     log: {0}' -f $log) -ForegroundColor DarkGray
    Push-Location $WorkDir
    try {
        & $Py @PyArgs 2>&1 | ForEach-Object {
            $line = "$_"; Write-Host $line
            Add-Content -Path $log -Value $line -Encoding UTF8
        }
        $code = $LASTEXITCODE
    } finally { Pop-Location }
    if ($code -ne 0) {
        if ($code -eq $CrashAtExit -and $DoneMarker -and (Select-String -Path $log -Pattern $DoneMarker -Quiet)) {
            Write-Host "  NOTE: '$Name' crashed at interpreter exit after finishing (0xC0000409); outputs are complete." -ForegroundColor Yellow
        } else {
            throw "Stage '$Name' failed (exit code $code). See $log, then resume with -From <stage>."
        }
    }
}

function Invoke-Step05([string]$Mode) {
    $feat = Join-Path $Root "data\calibration_norm\features_4s_50_calnorm_$Mode\all_multimodal_features.tsv"
    $out  = Join-Path $Here "step05_$Mode"
    if (-not (Test-Path $feat)) { throw "Missing $feat - run stage 3 first." }
    if ($Quick) {
        foreach ($m in @('svm', 'xgb', 'knn', 'nb')) {
            Invoke-Py "step05_${Mode}_$m" $S05 @('run_step05.py', '--features', $feat, '--output', $out,
                '--generate-splits', '--all', '--model', $m, '--no-save-models') 'GLOBAL SUMMARY'
        }
    } else {
        Invoke-Py "step05_$Mode" $S05 @('run_step05.py', '--features', $feat, '--output', $out,
            '--generate-splits', '--all', '--no-save-models') 'GLOBAL SUMMARY'
    }
}

function Test-Stage([int]$n) { return ($n -ge $From) -and ($n -le $To) }
function Write-Stage([int]$n, [string]$t) {
    Write-Host ''; Write-Host ('=' * 72) -ForegroundColor DarkCyan
    Write-Host (' [{0}] Stage {1}: {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm'), $n, $t) -ForegroundColor Cyan
    Write-Host ('=' * 72) -ForegroundColor DarkCyan
}

$t0 = Get-Date
try {
    if (Test-Stage 1) { Write-Stage 1 'ET re-processing keeping the calibration'
        Invoke-Py 'calnorm_step1_et' $Here @('step1_et_calibration.py') }

    if (Test-Stage 2) { Write-Stage 2 'Calibration features (eyes-open minute)'
        Invoke-Py 'calnorm_step2_features' $Here @('step2_calibration_features.py', '--workers', "$Workers") }

    if (Test-Stage 3) { Write-Stage 3 'Normalised feature matrices'
        Invoke-Py 'calnorm_step3_normalize' $Here @('step3_normalize.py') }

    if (Test-Stage 4) { Write-Stage 4 ('Step 05, PRIMARY mode center' + $(if ($Quick) { ' (quick)' } else { '' }))
        Invoke-Step05 'center' }

    if ((Test-Stage 5) -and $WithZscore) { Write-Stage 5 'Step 05, sensitivity mode zscore'
        Invoke-Step05 'zscore' }

    if (Test-Stage 6) { Write-Stage 6 'Comparison with the original results'
        Invoke-Py 'calnorm_step4_compare_center' $Here @('step4_compare.py', '--mode', 'center')
        if ($WithZscore) { Invoke-Py 'calnorm_step4_compare_zscore' $Here @('step4_compare.py', '--mode', 'zscore') } }

    $dt = (Get-Date) - $t0
    Write-Host ''; Write-Host ('Done in {0:hh}h {0:mm}m.' -f $dt) -ForegroundColor Green
}
catch { Write-Host ''; Write-Host "STOPPED: $_" -ForegroundColor Red; exit 1 }
