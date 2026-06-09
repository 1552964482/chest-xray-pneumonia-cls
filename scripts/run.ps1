[CmdletBinding()]
param(
    [string]$CondaExe = 'D:\anaconda\Scripts\conda.exe',
    [string]$EnvName = 'rapids-24',
    [string]$DataRoot = 'archive\chest_xray',
    [string]$OutDir = 'outputs\baseline',
    [int]$Epochs = 12,
    [int]$BatchSize = 64,
    [int]$NumWorkers = 4,
    [int]$ImageSize = 224,
    [ValidateSet('resnet18', 'densenet121', 'efficientnet_b0')]
    [string]$Arch = 'resnet18',
    [ValidateSet('light', 'medium', 'strong')]
    [string]$AugLevel = 'medium',
    [switch]$NoPretrained,
    [switch]$Tune,
    [string]$Lrs = '3e-4,1e-4,5e-4',
    [string]$WeightDecays = '1e-4,5e-5',
    [string]$BatchSizes = '32,64',
    [string]$AugLevels = 'medium,strong',
    [string]$HflipOptions = 'on,off',
    [int]$MaxTrials = 0,
    [switch]$Shuffle,
    [string]$Objective = 'best_val_auc'
)

$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = Resolve-Path (Join-Path $scriptDir '..')
Set-Location $rootDir

$defaultRawDataRoot = 'archive\chest_xray'
$defaultProtocolRoot = 'protocols\patient_v1'
$defaultProtocolManifest = Join-Path $defaultProtocolRoot 'manifest_train.csv'

if ($DataRoot -eq $defaultRawDataRoot -and (Test-Path $defaultProtocolManifest)) {
    $DataRoot = $defaultProtocolRoot
    Write-Host "[Info] Auto-switched data root to protocol: $DataRoot"
}

if (-not (Test-Path $CondaExe)) {
    throw "conda.exe not found: $CondaExe"
}

if (-not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir | Out-Null
}

$logsDir = Join-Path $OutDir 'logs'
if (-not (Test-Path $logsDir)) {
    New-Item -ItemType Directory -Path $logsDir | Out-Null
}

$startTime = Get-Date
$stamp = $startTime.ToString('yyyyMMdd_HHmmss')
$mode = if ($Tune) { 'tune' } else { 'train' }
$logFile = Join-Path $logsDir ("{0}_{1}.log" -f $mode, $stamp)

if ($Tune) {
    $runTargetArgs = @(
        'scripts/tune_hparams.py',
        '--data-root', $DataRoot,
        '--out-dir', $OutDir,
        '--arch', $Arch,
        '--epochs', $Epochs,
        '--num-workers', $NumWorkers,
        '--image-size', $ImageSize,
        '--seed', 42,
        '--lrs', $Lrs,
        '--weight-decays', $WeightDecays,
        '--batch-sizes', $BatchSizes,
        '--aug-levels', $AugLevels,
        '--hflip-options', $HflipOptions,
        '--max-trials', $MaxTrials,
        '--objective', $Objective,
        '--require-cuda'
    )
    if ($Shuffle) {
        $runTargetArgs += '--shuffle'
    }
    if ($NoPretrained) {
        $runTargetArgs += '--no-pretrained'
    }
}
else {
    $runTargetArgs = @(
        'scripts/train.py',
        '--data-root', $DataRoot,
        '--output-dir', $OutDir,
        '--epochs', $Epochs,
        '--batch-size', $BatchSize,
        '--num-workers', $NumWorkers,
        '--image-size', $ImageSize,
        '--arch', $Arch,
        '--aug-level', $AugLevel,
        '--require-cuda'
    )
    if ($NoPretrained) {
        $runTargetArgs += '--no-pretrained'
    }
}

Write-Host "[Start] $($startTime.ToString('yyyy-MM-dd HH:mm:ss'))"
Write-Host "[Run] mode=$mode env=$EnvName data_root=$DataRoot out_dir=$OutDir"
Write-Host "[Log] $logFile"

'' | Set-Content -Path $logFile -Encoding utf8
("[Start] {0}" -f $startTime.ToString('yyyy-MM-dd HH:mm:ss')) | Add-Content -Path $logFile -Encoding utf8
("[Run] mode={0} env={1} data_root={2} out_dir={3}" -f $mode, $EnvName, $DataRoot, $OutDir) | Add-Content -Path $logFile -Encoding utf8

$transcriptStarted = $false
$oldErrorAction = $ErrorActionPreference
$oldPythonUnbuffered = $env:PYTHONUNBUFFERED
$runArgs = @('run', '--no-capture-output', '-n', $EnvName, 'python') + $runTargetArgs

try {
    Start-Transcript -Path $logFile -Append | Out-Null
    $transcriptStarted = $true

    # Keep native stderr from being treated as terminating errors.
    $ErrorActionPreference = 'Continue'
    $env:PYTHONUNBUFFERED = '1'

    $proc = Start-Process -FilePath $CondaExe `
        -ArgumentList $runArgs `
        -NoNewWindow `
        -Wait `
        -PassThru
    $exitCode = $proc.ExitCode
}
finally {
    $ErrorActionPreference = $oldErrorAction
    $env:PYTHONUNBUFFERED = $oldPythonUnbuffered
    if ($transcriptStarted) {
        Stop-Transcript | Out-Null
    }
}

if ($exitCode -ne 0) {
    ("[Error] run failed with exit code: {0}" -f $exitCode) | Add-Content -Path $logFile -Encoding utf8
    throw "run failed with exit code: $exitCode"
}

$endTime = Get-Date
$duration = New-TimeSpan -Start $startTime -End $endTime
$durationText = $duration.ToString("hh\:mm\:ss")

if ($Tune) {
    Write-Host "[Done] $($endTime.ToString('yyyy-MM-dd HH:mm:ss'))"
    Write-Host ("[Time] elapsed={0}" -f $durationText)
    Write-Host "[Done] Tuning outputs in: $OutDir"
    Write-Host "[Done] Full log: $logFile"
    Get-ChildItem -Path $OutDir -File | Select-Object -ExpandProperty Name | ForEach-Object { "  - $_" }
    return
}

$exportDir = Join-Path $OutDir 'export'
if (-not (Test-Path $exportDir)) {
    New-Item -ItemType Directory -Path $exportDir | Out-Null
}

$artifacts = @(
    'loss_curve.png',
    'acc_curve.png',
    'confusion_matrix.png',
    'confusion_matrix_default.png',
    'confusion_matrix_optimized.png',
    'roc_curve.png',
    'pr_curve.png',
    'summary.json',
    'history.json',
    'classification_report.json',
    'classification_report_default.json',
    'classification_report_optimized.json',
    'threshold_metrics.json',
    'error_analysis.json',
    'error_analysis.md'
)

foreach ($name in $artifacts) {
    $src = Join-Path $OutDir $name
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $exportDir $name) -Force
    }
}

$gradcamDir = Join-Path $OutDir 'gradcam'
if (Test-Path $gradcamDir) {
    $exportGradcam = Join-Path $exportDir 'gradcam'
    Copy-Item -Path $gradcamDir -Destination $exportGradcam -Recurse -Force
}

$summaryPath = Join-Path $OutDir 'summary.json'
if (-not (Test-Path $summaryPath)) {
    "[Error] summary.json is missing after training." | Add-Content -Path $logFile -Encoding utf8
    throw "summary.json is missing after training: $summaryPath"
}

"" | Add-Content -Path $logFile -Encoding utf8
("[Done] {0}" -f $endTime.ToString('yyyy-MM-dd HH:mm:ss')) | Add-Content -Path $logFile -Encoding utf8
("[Time] elapsed={0}" -f $durationText) | Add-Content -Path $logFile -Encoding utf8

Write-Host "[Done] $($endTime.ToString('yyyy-MM-dd HH:mm:ss'))"
Write-Host ("[Time] elapsed={0}" -f $durationText)
Write-Host "[Done] Exported artifacts to: $exportDir"
Write-Host "[Done] Full log: $logFile"
Get-ChildItem -Path $exportDir -File | Select-Object -ExpandProperty Name | ForEach-Object { "  - $_" }
