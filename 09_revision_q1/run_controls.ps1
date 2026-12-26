<#
.SYNOPSIS
  Q1 revision: control analyses and the early-vs-late fusion comparison.
  Nothing in 05_models, 07_calibration_norm or 08_inner_k is modified.

.DESCRIPTION
  From the repository root, in PowerShell:
      powershell -ExecutionPolicy Bypass -File 09_revision_q1\run_controls.ps1
  Resume from a stage:   ... -From 6
  Logs: 09_revision_q1\logs\   Outputs: 09_revision_q1\results\

  Stages (minutes each, except 6)
    1  Position-only model (fixed block order), Case 5 design
    2  Time-matched pairs on the main run's predictions, all models, cases 1-5
    3  2-Back as external validation + Bedford correlation (primary model, LR)
    4  Late fusion of the per-modality ablation runs (LR, SVM; cases 3-5)
    5  Early vs late fusion, per subject, Wilcoxon + Holm
    6  Detrended control matrix + Step 05 (LR, cases 3-5) on it + aggregation
       (~1 h: LR only)
#>
param([int]$From = 1, [int]$To = 6)

# 'Continue': in Windows PowerShell 5.1 a native command's stderr (Python logging)
# becomes a terminating NativeCommandError under 'Stop'.
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$Here = $PSScriptRoot
$Root = Split-Path -Parent $Here
$Py   = Join-Path $Root 'venv\Scripts\python.exe'
$S05  = Join-Path $Root '05_models'
$Feat = Join-Path $Root 'data\calibration_norm\features_4s_50_calnorm_center\all_multimodal_features.tsv'
$Main = Join-Path $Root '07_calibration_norm\step05_center'
$Abl  = Join-Path $Root '07_calibration_norm\ablation_center'
$Beh  = Join-Path $Root '06_paper_analyses\results\behavioral\blocks_behavioral.tsv'
$Out  = Join-Path $Here 'results'
$Logs = Join-Path $Here 'logs'
New-Item -ItemType Directory -Force -Path $Out, $Logs | Out-Null

function Run([string]$Name, [string]$WorkDir, [string[]]$PyArgs) {
    $log = Join-Path $Logs "$Name.log"
    Write-Host ''; Write-Host "== $Name" -ForegroundColor Cyan
    Push-Location $WorkDir
    try { & $Py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log; $code = $LASTEXITCODE } finally { Pop-Location }
    # torch can abort at interpreter exit on Windows after finishing (0xC0000409)
    if ($code -ne 0 -and $code -ne -1073740791) { throw "$Name failed ($code). See $log" }
}
function Stage([int]$n) { return ($n -ge $From) -and ($n -le $To) }

if (Stage 1) { Run 'c1_position' $Here @('controls.py', 'position', '--features', $Feat, '--out', "$Out\controls") }
if (Stage 2) { Run 'c2_pairs' $Here @('controls.py', 'pairs', '--features', $Feat, '--out', "$Out\controls",
                                      '--results_dir', "$Main\results", '--cases', '1', '2', '3', '4', '5') }
if (Stage 3) { Run 'c3_twoback' $Here @('controls.py', 'twoback', '--features', $Feat, '--out', "$Out\controls",
                                        '--behavioral', $Beh) }
if (Stage 4) { Run 'c4_late_fusion' $Here @('late_fusion.py', '--root', $Abl, '--pattern', '{mod}',
                                            '--cases', '3', '4', '5', '--models', 'lr', 'svm',
                                            '--out', "$Out\fusion_late") }
if (Stage 5) {
    Run 'c5_compare_fusion' $Here @('compare_fusion.py', '--early', "$Main\results",
                                    '--late', "$Out\fusion_late\results", '--out', "$Out\fusion_comparison.csv")
    Run 'c5_aggregate_late' $S05 @('analysis_aggregate.py', '--results_dir', "$Out\fusion_late\results",
                                   '--cases', '3', '4', '5', '--models', 'lr', 'svm')
}
if (Stage 6) {
    $Dt = Join-Path $Root 'data\revision_q1\features_4s_50_calnorm_center_detrended'
    $DtRun = Join-Path $Out 'step05_detrended'
    Run 'c6_detrend_matrix' $Here @('controls.py', 'detrend', '--features', $Feat, '--out', $Dt)
    # Same folds as the main run; never share the fold-selection cache (its key ignores feature values).
    New-Item -ItemType Directory -Force -Path $DtRun | Out-Null
    Copy-Item -Recurse -Force "$Main\splits" "$DtRun\splits"
    Run 'c6_step05_lr' $S05 @('run_step05.py', '--features', "$Dt\all_multimodal_features.tsv", '--output', $DtRun,
                              '--model', 'lr', '--case', '3', '--case', '4', '--case', '5', '--no-save-models', '--no-plots')
    Run 'c6_aggregate' $S05 @('analysis_aggregate.py', '--results_dir', "$DtRun\results",
                              '--cases', '3', '4', '5', '--models', 'lr')
}
Write-Host ''; Write-Host "Done. Results in $Out" -ForegroundColor Green
