<#
.SYNOPSIS
  Q1 revision: sensitivity of the primary model (LR, cases 3-5) to top-k.
  Pre-specified: k = 40 stays the paper's value whatever this shows; this is
  reported as robustness, never used to choose k.  Nothing in 05_models,
  07_calibration_norm or 08_inner_k is modified.

.DESCRIPTION
  From the repository root, in PowerShell:
      powershell -ExecutionPolicy Bypass -File 09_revision_q1\run_k_sensitivity.ps1
  Grid (pool sizes: EEG 1029, ET 20, ECG 14; k >= pool means "all features"):
      all : 10 20 40 80 160
      eeg : 10 20 40 80 160
      et  : 5 10 20
      ecg : 5 10 14
  16 LR runs, ~2-5 min each (~1 h).  Re-running skips configs already done.
  Logs: 09_revision_q1\logs\k_*.log   Outputs: 09_revision_q1\results\k_sensitivity\
#>
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$Here = $PSScriptRoot
$Root = Split-Path -Parent $Here
$Py   = Join-Path $Root 'venv\Scripts\python.exe'
$S05  = Join-Path $Root '05_models'
$Feat = Join-Path $Root 'data\calibration_norm\features_4s_50_calnorm_center\all_multimodal_features.tsv'
$Main = Join-Path $Root '07_calibration_norm\step05_center'
$Out  = Join-Path $Here 'results\k_sensitivity'
$Logs = Join-Path $Here 'logs'
New-Item -ItemType Directory -Force -Path $Out, $Logs | Out-Null

function Run([string]$Name, [string]$WorkDir, [string[]]$PyArgs) {
    $log = Join-Path $Logs "$Name.log"
    Write-Host ''; Write-Host "== $Name" -ForegroundColor Cyan
    Push-Location $WorkDir
    try { & $Py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log; $code = $LASTEXITCODE } finally { Pop-Location }
    if ($code -ne 0 -and $code -ne -1073740791) { throw "$Name failed ($code). See $log" }
}

$grid = [ordered]@{
    'all' = @(10, 20, 40, 80, 160)
    'eeg' = @(10, 20, 40, 80, 160)
    'et'  = @(5, 10, 20)
    'ecg' = @(5, 10, 14)
}
$wrapper = Join-Path $Here 'run_step05_k.py'
foreach ($mod in $grid.Keys) {
    foreach ($k in $grid[$mod]) {
        $name = "${mod}_k$k"
        $dir  = Join-Path $Out $name
        if (Test-Path (Join-Path $dir 'results\case5\lr_fold_predictions.csv')) { Write-Host "skip $name (done)"; continue }
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        # Same folds as the main run.
        Copy-Item -Recurse -Force "$Main\splits" "$dir\splits"
        $a = @($wrapper, '--top-k', "$k", '--features', $Feat, '--output', $dir, '--model', 'lr',
               '--case', '3', '--case', '4', '--case', '5', '--no-save-models', '--no-plots')
        if ($mod -ne 'all') { $a += @('--modality', $mod) }
        Run "k_$name" $S05 $a
    }
}
Run 'k_summary' $Here @('k_sensitivity_summary.py', '--root', $Out, '--out', $Out)
Write-Host ''; Write-Host "Done. Table and figures in $Out" -ForegroundColor Green
