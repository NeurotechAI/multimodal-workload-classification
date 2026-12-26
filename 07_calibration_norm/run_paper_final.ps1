<#
.SYNOPSIS
  Final paper run on the calibration-normalised (center) results:
  freeze, post-hoc analyses, modality ablation, paper tables, methods figures.

.DESCRIPTION
  Run in PowerShell from the repository root:
      powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_paper_final.ps1
  Resume from a stage (e.g. after an interruption in the ablation):
      powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_paper_final.ps1 -From 3
  Logs: 07_calibration_norm\logs\final_<stage>.log

  Prerequisite: 07_calibration_norm\step05_center\results with the 9 models
  (done 2026-10-22).  Nothing in 05_models\results (unnormalised run) is touched.

  Stages
    1  Freeze code: commit pending code (no outputs) and tag paper-v2
    2  Post-hoc analyses on step05_center: subject-level aggregation with
       bootstrap CIs, ROC, per-subject, statistics, report; permutation null
       (logistic regression, cases 3-5, -NPerm permutations, -Workers in
       parallel); learning curve (logistic regression, cases 3 and 5)
       -> step05_center\results\..., step05_center\results_summary.md
    3  Modality ablation on the normalised matrix, cases 3-5, SVM + LR
       -> 07_calibration_norm\ablation_center\<config>\results
    4  Paper tables (main + ablation), behavioural manipulation check,
       R-peak detector check, provenance
       -> 06_paper_analyses\results\{classification,behavioral,ecg,RUN_INFO.txt}
    5  Methods figures (pipeline diagram, ICA validation, worked example)
       -> 06_paper_analyses\results\methods_figures
#>
param(
    [int]$From = 1,
    [int]$To = 5,
    [int]$Workers = 4,
    [int]$NPerm = 1000,
    [string]$RefitModel = 'lr',
    [string[]]$AblationModels = @('svm', 'lr'),
    [int[]]$AblationCases = @(3, 4, 5),
    [string]$Tag = 'paper-v2'
)

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$Here   = $PSScriptRoot
$Root   = Split-Path -Parent $Here
$Py     = Join-Path $Root 'venv\Scripts\python.exe'
$S05    = Join-Path $Root '05_models'
$S06    = Join-Path $Root '06_paper_analyses'
$LogDir = Join-Path $Here 'logs'
$Feat   = Join-Path $Root 'data\calibration_norm\features_4s_50_calnorm_center\all_multimodal_features.tsv'
$Main   = Join-Path $Here 'step05_center'
$Abl    = Join-Path $Here 'ablation_center'
$Bids   = Join-Path $Root 'data\raw_bids'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
if (-not (Test-Path $Py))   { Write-Host "Python venv not found at $Py" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Feat)) { Write-Host "Missing $Feat" -ForegroundColor Red; exit 1 }

# Windows: torch/OpenMP can abort the interpreter AFTER all outputs are written
# (0xC0000409).  The scripts that import torch now leave with os._exit, but a
# crash at exit is still accepted if the log shows the run finished.
$CrashAtExit = -1073740791

function Invoke-Py {
    param([string]$Name, [string]$WorkDir, [string[]]$PyArgs, [string]$DoneMarker = '', [switch]$Optional)
    $log = Join-Path $LogDir ("final_$Name.log")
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
            Write-Host "  NOTE: '$Name' crashed at interpreter exit after finishing; outputs are complete." -ForegroundColor Yellow
        } elseif ($Optional) {
            Write-Host "  WARNING: '$Name' exited with code $code (non-blocking). See $log" -ForegroundColor Yellow
        } else {
            throw "Stage '$Name' failed (exit code $code). See $log, then resume with -From <stage>."
        }
    }
}

function Write-Stage([int]$n, [string]$t) {
    Write-Host ''
    Write-Host ('=' * 72) -ForegroundColor DarkCyan
    Write-Host (' [{0}] Stage {1}: {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm'), $n, $t) -ForegroundColor Cyan
    Write-Host ('=' * 72) -ForegroundColor DarkCyan
}
function Test-Stage([int]$n) { return ($n -ge $From) -and ($n -le $To) }

$t0 = Get-Date
try {
    # 1 ------------------------------------------------------------------
    if (Test-Stage 1) {
        Write-Stage 1 "Freeze code (git commit + tag $Tag)"
        Push-Location $Root
        try {
            # code and small result tables only; outputs stay ignored
            git add -- .gitignore 05_models/*.py `
                07_calibration_norm/*.py 07_calibration_norm/*.ps1 07_calibration_norm/README.md `
                07_calibration_norm/comparison_*.csv `
                08_inner_k/*.py 08_inner_k/*.ps1 08_inner_k/README.md 08_inner_k/comparison_innerk.csv `
                06_paper_analyses/methods_figures.py 06_paper_analyses/README.md
            git diff --cached --quiet
            if ($LASTEXITCODE -ne 0) {
                git commit -m "Paper v2: resting-calibration normalisation (07), inner-k comparison (08), L2 logistic regression in Step 05 and the refit analyses, os._exit after torch runs on Windows, final run script, methods figures"
                if ($LASTEXITCODE -ne 0) { throw 'git commit failed' }
            } else { Write-Host '  nothing new to commit' }
            git rev-parse -q --verify "refs/tags/$Tag" | Out-Null
            if ($LASTEXITCODE -ne 0) {
                git tag -a $Tag -m "Code of the final paper run: calibration-normalised (center) features, top-40 in-fold, 9 models"
                if ($LASTEXITCODE -ne 0) { throw 'git tag failed' }
                Write-Host "  tagged $Tag"
            } else { Write-Host "  tag $Tag already exists (left unchanged)" }
            git log -1 --oneline
        } finally { Pop-Location }
    }

    # 2 ------------------------------------------------------------------
    if (Test-Stage 2) {
        Write-Stage 2 "Post-hoc analyses (permutation: $RefitModel, $NPerm perms, cases 3-5; learning curve: cases 3, 5)"
        Invoke-Py 'stage2_posthoc' $S05 @('run_analyses.py',
            '--features', $Feat,
            '--results_dir', (Join-Path $Main 'results'),
            '--splits_dir', (Join-Path $Main 'splits'),
            '--fig_dir', (Join-Path $Main 'figures\analysis'),
            '--out', (Join-Path $Main 'results_summary.md'),
            '--refit_model', $RefitModel,
            '--permutation', '--perm_cases', '3', '4', '5', '--n_perm', "$NPerm", '--n_jobs', "$Workers",
            '--learning-curve', '--lc_cases', '3', '5') 'All done'
    }

    # 3 ------------------------------------------------------------------
    if (Test-Stage 3) {
        Write-Stage 3 ('Modality ablation, normalised features (cases {0}; models {1})' -f ($AblationCases -join ','), ($AblationModels -join ','))
        $configs = [ordered]@{
            'eeg'         = @('--modality', 'eeg')
            'et'          = @('--modality', 'et')
            'ecg'         = @('--modality', 'ecg')
            'eeg_ecg'     = @('--modality', 'eeg', 'ecg')
            'et_nopupil'  = @('--modality', 'et', '--drop-regex', '^pupil_')
            'all_nopupil' = @('--drop-regex', '^pupil_')
            'pupil_only'  = @('--keep-regex', '^pupil_')
        }
        $caseArgs = @()
        foreach ($c in $AblationCases) { $caseArgs += @('--case', "$c") }
        foreach ($name in $configs.Keys) {
            $out = Join-Path $Abl $name
            foreach ($m in $AblationModels) {
                $a = @('run_step05.py', '--features', $Feat, '--output', $out, '--model', $m,
                       '--no-save-models', '--no-plots') + $caseArgs + $configs[$name]
                Invoke-Py "stage3_ablation_${name}_$m" $S05 $a 'GLOBAL SUMMARY'
            }
            $agg = @('analysis_aggregate.py', '--results_dir', (Join-Path $out 'results'), '--cases') +
                   @($AblationCases | ForEach-Object { "$_" }) + @('--models') + $AblationModels
            Invoke-Py "stage3_ablation_${name}_aggregate" $S05 $agg
        }
    }

    # 4 ------------------------------------------------------------------
    if (Test-Stage 4) {
        Write-Stage 4 'Paper tables, manipulation check, R-peak check, provenance'
        Invoke-Py 'stage4_collect_results' $S06 @('collect_results.py',
            '--main', (Join-Path $Main 'results'), '--ablation-root', $Abl,
            '--out', 'results\classification')
        Invoke-Py 'stage4_behavioral' $S06 @('behavioral_bedford.py', '--bids-root', $Bids, '--out', 'results\behavioral')
        Invoke-Py 'stage4_ecg_rpeak_check' $S06 @('ecg_rpeak_detector_check.py', '--bids-root', $Bids, '--out', 'results\ecg') -Optional
        $info = Join-Path $S06 'results\RUN_INFO.txt'
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $info) | Out-Null
        $lines = @(
            "finished:   $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
            "started:    $($t0.ToString('yyyy-MM-dd HH:mm'))",
            "git commit: $(git -C $Root rev-parse HEAD)",
            "git tags:   $(git -C $Root tag --points-at HEAD)",
            "git dirty:  $((git -C $Root status --porcelain --untracked-files=no | Measure-Object).Count) tracked files modified",
            "main run:   $Main (calibration-normalised, center; top-40 in-fold)",
            "features:   $Feat",
            "permutation: $RefitModel, $NPerm permutations, cases 3-5",
            "ablation:   $Abl ($($AblationModels -join ', '); cases $($AblationCases -join ', '))",
            "python:     $(& $Py --version 2>&1)",
            '', 'pip freeze:'
        ) + (& $Py -m pip freeze)
        Set-Content -Path $info -Value $lines -Encoding UTF8
        Write-Host "  provenance -> $info"
    }

    # 5 ------------------------------------------------------------------
    if (Test-Stage 5) {
        Write-Stage 5 'Methods figures'
        Invoke-Py 'stage5_methods_figures' $S06 @('methods_figures.py',
            '--bids-root', $Bids, '--processed-root', (Join-Path $Root 'data\processed'),
            '--out', 'results\methods_figures')
    }

    $dt = (Get-Date) - $t0
    Write-Host ''
    Write-Host ('All requested stages finished in {0:%d}d {0:hh}h {0:mm}m.' -f $dt) -ForegroundColor Green
}
catch {
    Write-Host ''
    Write-Host "STOPPED: $_" -ForegroundColor Red
    exit 1
}
