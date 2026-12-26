<#
.SYNOPSIS
  Freeze the pipeline and regenerate every number used in the paper.

.DESCRIPTION
  Run in PowerShell from the repository root:
      powershell -ExecutionPolicy Bypass -File 06_paper_analyses\run_paper_pipeline.ps1
  Resume after an interruption from a given stage:
      powershell -ExecutionPolicy Bypass -File 06_paper_analyses\run_paper_pipeline.ps1 -From 7
  Logs: 06_paper_analyses\logs\<stage>.log (UTF-8)

  Stages
    0  Freeze code: commit pending changes and tag paper-v1
    1  Archive the previous outputs (moved, nothing is deleted), including
       data\raw_bids (converted with reception times)
    2  BIDS conversion on the common LSL clock (00_transform_BIDS: EEG,
       metadata patch, eye tracking, ECG), README and participants.* restored
       from the archived BIDS; BIDS validators and physiological sync check
       of the new and the archived BIDS (non-blocking)
    3  Step 02  preprocessing, all modalities (EEG now with ocular ICA)
    4  Step 02  ICA validation report (non-blocking)
    5  Step 03  feature extraction (4 s windows, 2 s stride)
    6  Step 04  feature selection, 1-Back vs 3-Back, block-level permutation null
    7  Step 05  5 cases x 8 models
    8  Post-hoc analyses: aggregation, ROC, permutation null, per-subject,
       learning curve, statistics, report (05_models\results_summary.md)
    9  Modality ablation (cases 3-5, SVM and XGBoost by default)
    10 Paper tables, behavioural manipulation check, R-peak detector check,
       run provenance

  Pending items that no stage produces yet: README.md, 'Pending for the paper'.
#>
param(
    [int]$From = 0,
    [int]$To = 10,
    [int]$Workers = 4,
    [string[]]$AblationModels = @('svm', 'xgb'),
    [int[]]$AblationCases = @(3, 4, 5)
)

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$Here   = $PSScriptRoot
$Root   = Split-Path -Parent $Here
$Py     = Join-Path $Root 'venv\Scripts\python.exe'
$LogDir = Join-Path $Here 'logs'
$Stamp  = Get-Date -Format 'yyyyMMdd'
$Feat   = '..\data\features_4s_50\all_multimodal_features.tsv'
$S00    = Join-Path $Root '00_transform_BIDS'
$S02    = Join-Path $Root '02_process_raw_data'
$S03    = Join-Path $Root '03_feature_extraction'
$S04    = Join-Path $Root '04_feature_selection'
$S05    = Join-Path $Root '05_models'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

if (-not (Test-Path $Py)) { Write-Host "Python venv not found at $Py" -ForegroundColor Red; exit 1 }

function Write-Stage([int]$n, [string]$title) {
    Write-Host ''
    Write-Host ('=' * 72) -ForegroundColor DarkCyan
    Write-Host (' [{0}] Stage {1}: {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm'), $n, $title) -ForegroundColor Cyan
    Write-Host ('=' * 72) -ForegroundColor DarkCyan
}

function Invoke-Py {
    param([string]$Name, [string]$WorkDir, [string[]]$PyArgs, [switch]$Optional)
    $log = Join-Path $LogDir ($Name + '.log')
    Write-Host ('  -> python {0}' -f ($PyArgs -join ' '))
    Write-Host ('     log: {0}' -f $log) -ForegroundColor DarkGray
    Push-Location $WorkDir
    try {
        & $Py @PyArgs 2>&1 | ForEach-Object {
            $line = "$_"
            Write-Host $line
            Add-Content -Path $log -Value $line -Encoding UTF8
        }
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($code -ne 0) {
        if ($Optional) {
            Write-Host "  WARNING: '$Name' exited with code $code (non-blocking). See $log" -ForegroundColor Yellow
        } else {
            throw "Stage '$Name' failed (exit code $code). See $log, fix it, then resume with -From <stage>."
        }
    }
}

function Move-ToArchive([string]$Src, [string]$ArchiveDir) {
    if (Test-Path $Src) {
        New-Item -ItemType Directory -Force -Path $ArchiveDir | Out-Null
        $dst = Join-Path $ArchiveDir (Split-Path -Leaf $Src)
        Move-Item -Path $Src -Destination $dst -ErrorAction Stop
        Write-Host "  archived $Src -> $dst"
    }
}

function Test-Stage([int]$n) { return ($n -ge $From -and $n -le $To) }

$t0 = Get-Date
try {
    # 0 ------------------------------------------------------------------
    if (Test-Stage 0) {
        Write-Stage 0 'Freeze code (git commit + tag paper-v1)'
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            throw 'git not found in PATH. Commit and tag manually, then resume with -From 1.'
        }
        Push-Location $Root
        try {
            # 00_transform_BIDS also carries clock_qc_*.tsv and validation_report.tsv of
            # the stage-2 conversion (provenance of data\raw_bids)
            git add -- .gitignore requirements.txt 00_transform_BIDS `
                02_process_raw_data 03_feature_extraction/features_ecg.py `
                05_models/run_step05.py 05_models/analysis_common.py 05_models/statistical_comparison.py `
                06_paper_analyses
            git diff --cached --quiet
            if ($LASTEXITCODE -ne 0) {
                git commit -m "Paper freeze: BIDS conversion on the common LSL clock, ocular ICA and Pan-Tompkins-only R-peaks in Step 02, RR intervals adjacent to artefact beats dropped in Step 03, ablation filters in Step 05, 8 models in post-hoc analyses, paper analyses"
                if ($LASTEXITCODE -ne 0) { throw 'git commit failed' }
            } else {
                Write-Host '  nothing new to commit'
            }
            git rev-parse -q --verify refs/tags/paper-v1 | Out-Null
            if ($LASTEXITCODE -ne 0) {
                git tag -a paper-v1 -m "Code frozen for the paper: every reported number comes from this tag"
                if ($LASTEXITCODE -ne 0) { throw 'git tag failed' }
                Write-Host '  tagged paper-v1'
            } else {
                Write-Host '  tag paper-v1 already exists (left unchanged)'
            }
            git log -1 --oneline
        } finally {
            Pop-Location
        }
    }

    # 1 ------------------------------------------------------------------
    if (Test-Stage 1) {
        Write-Stage 1 'Archive previous outputs (moved, nothing deleted)'
        # BIDS converted with reception times: README and participants.* are
        # restored from here in stage 2
        Move-ToArchive (Join-Path $Root 'data\raw_bids') (Join-Path $Root "data\_archive_raw_bids_reception_$Stamp")
        $dataArch = Join-Path $Root "data\_archive_preICA_$Stamp"
        foreach ($d in 'processed', 'features_4s_50', 'feature_selection_4s_50_binary', 'results') {
            Move-ToArchive (Join-Path $Root "data\$d") $dataArch
        }
        $m5Arch = Join-Path $S05 "_archive_preICA_$Stamp"
        foreach ($d in 'results', 'figures', 'splits', 'fold_selection_cache', 'models', 'ablation', 'results_summary.md') {
            Move-ToArchive (Join-Path $S05 $d) $m5Arch
        }
    }

    # 2 ------------------------------------------------------------------
    if (Test-Stage 2) {
        Write-Stage 2 'BIDS conversion on the common LSL clock'
        $bidsDir = Join-Path $Root 'data\raw_bids'
        $prevBids = Get-ChildItem (Join-Path $Root 'data') -Directory -Filter '_archive_raw_bids_reception_*' |
            Sort-Object Name | Select-Object -Last 1
        if (-not $prevBids) { throw 'No data\_archive_raw_bids_reception_* found: run stage 1 first.' }
        $prevBids = Join-Path $prevBids.FullName 'raw_bids'
        Invoke-Py 'stage2_bids_eeg' (Join-Path $S00 'eeg') @('lsl_to_bids.py')
        Invoke-Py 'stage2_bids_patch_metadata' $S00 @('patch_bids_metadata.py')
        Invoke-Py 'stage2_bids_eyetracking' (Join-Path $S00 'eyetracking') @('lsl_to_bids.py')
        Invoke-Py 'stage2_bids_ecg' (Join-Path $S00 'ecg') @('lsl_to_bids.py')
        # Hand-edited files that mne-bids regenerates empty
        foreach ($f in 'README', 'participants.tsv', 'participants.json') {
            $src = Join-Path $prevBids $f
            if (Test-Path $src) {
                Copy-Item $src (Join-Path $bidsDir $f) -Force
                Write-Host "  restored $f from $prevBids"
            }
        }
        Invoke-Py 'stage2_bids_validators' $S00 @('run_all_validations.py', '--workers', "$Workers") -Optional
        Invoke-Py 'stage2_sync_check_new' $Here @('sync_check_bids.py', '--bids-root', '..\data\raw_bids', '--out', 'results\sync_check') -Optional
        Invoke-Py 'stage2_sync_check_previous' $Here @('sync_check_bids.py', '--bids-root', $prevBids, '--out', 'results\sync_check_previous_bids') -Optional
    }

    # 3 ------------------------------------------------------------------
    if (Test-Stage 3) {
        Write-Stage 3 'Step 02 - preprocessing (EEG with ocular ICA, ET, ECG)'
        Invoke-Py 'stage3_step02_preprocessing' $S02 @('run_step02.py', '--bids-root', '..\data\raw_bids', '--output-root', '..\data\processed')
    }

    # 4 ------------------------------------------------------------------
    if (Test-Stage 4) {
        Write-Stage 4 'Step 02 - ICA validation'
        Invoke-Py 'stage4_validate_ica' $S02 @('validate_eeg_ica.py', '--bids-root', '..\data\raw_bids', '--processed-root', '..\data\processed') -Optional
    }

    # 5 ------------------------------------------------------------------
    if (Test-Stage 5) {
        Write-Stage 5 'Step 03 - feature extraction'
        Invoke-Py 'stage5_step03_features' $S03 @('run_step03.py', '--processed-root', '..\data\processed', '--output-root', '..\data\features_4s_50', '--workers', "$Workers")
    }

    # 6 ------------------------------------------------------------------
    if (Test-Stage 6) {
        Write-Stage 6 'Step 04 - feature selection (binary, permutation null)'
        Invoke-Py 'stage6_step04_selection' $S04 @('run_feature_selection.py', '--input_dir', '..\data\features_4s_50', '--output_dir', '..\data\feature_selection_4s_50_binary', '--binary')
    }

    # 7 ------------------------------------------------------------------
    if (Test-Stage 7) {
        Write-Stage 7 'Step 05 - classification, 5 cases x 8 models'
        Invoke-Py 'stage7_step05_classification' $S05 @('run_step05.py', '--features', $Feat, '--output', '.', '--generate-splits', '--all')
    }

    # 8 ------------------------------------------------------------------
    if (Test-Stage 8) {
        Write-Stage 8 'Post-hoc analyses'
        Invoke-Py 'stage8_posthoc_analyses' $S05 @('run_analyses.py', '--features', $Feat, '--learning-curve', '--permutation')
    }

    # 9 ------------------------------------------------------------------
    if (Test-Stage 9) {
        Write-Stage 9 ('Modality ablation (cases {0}; models {1})' -f ($AblationCases -join ','), ($AblationModels -join ','))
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
            $out = "ablation\$name"
            foreach ($m in $AblationModels) {
                $a = @('run_step05.py', '--features', $Feat, '--output', $out, '--model', $m,
                       '--no-save-models', '--no-plots') + $caseArgs + $configs[$name]
                Invoke-Py "stage9_ablation_${name}_$m" $S05 $a
            }
            Invoke-Py "stage9_ablation_${name}_aggregate" $S05 @('analysis_aggregate.py', '--results_dir', "$out\results")
        }
    }

    # 10 -----------------------------------------------------------------
    if (Test-Stage 10) {
        Write-Stage 10 'Paper tables, manipulation check, provenance'
        Invoke-Py 'stage10_collect_results' $Here @('collect_results.py', '--main', '..\05_models\results', '--ablation-root', '..\05_models\ablation', '--out', 'results\classification')
        Invoke-Py 'stage10_behavioral' $Here @('behavioral_bedford.py', '--bids-root', '..\data\raw_bids', '--out', 'results\behavioral')
        Invoke-Py 'stage10_ecg_rpeak_check' $Here @('ecg_rpeak_detector_check.py', '--bids-root', '..\data\raw_bids', '--out', 'results\ecg') -Optional
        # TODO (paper 3.3): data-quality table per modality inside the 352 analysed
        # 1-Back/3-Back blocks (ET valid samples, ECG clean beats and blocks failing
        # recording_quality, ICA components removed and fit chunks kept). Not
        # implemented yet; see README.md, 'Pending for the paper'.
        # TODO (paper 3.3): figures - pipeline diagram, ICA validation, ET/ECG example.
        $info = Join-Path $Here 'results\RUN_INFO.txt'
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $info) | Out-Null
        $lines = @(
            "finished:   $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
            "started:    $($t0.ToString('yyyy-MM-dd HH:mm'))",
            "git commit: $(git -C $Root rev-parse HEAD)",
            "git tags:   $(git -C $Root tag --points-at HEAD)",
            "python:     $(& $Py --version 2>&1)",
            '', 'pip freeze:'
        ) + (& $Py -m pip freeze)
        Set-Content -Path $info -Value $lines -Encoding UTF8
        Write-Host "  provenance -> $info"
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
