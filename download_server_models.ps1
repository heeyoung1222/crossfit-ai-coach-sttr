$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Server = "aibig25@114.71.219.65"
$RemoteRoot = "~/jung_hy/2026_deeplearning_project"

$SttrDir = Join-Path $ProjectRoot "runs\sttr"
$SttrSampleSupervisedDir = Join-Path $ProjectRoot "runs\sttr_sample_supervised"
$SampleHeadDir = Join-Path $ProjectRoot "runs\sample_error_head"
$SampleExerciseHeadDir = Join-Path $ProjectRoot "runs\sample_exercise_head"
$PushJerkSampleHeadDir = Join-Path $ProjectRoot "runs\push_jerk_sample_head"
$PressSpecialistDir = Join-Path $ProjectRoot "runs\press_specialist"
$PushJerkSpecialistDir = Join-Path $ProjectRoot "runs\push_jerk_specialist"
New-Item -ItemType Directory -Force -Path $SttrDir | Out-Null
New-Item -ItemType Directory -Force -Path $SttrSampleSupervisedDir | Out-Null
New-Item -ItemType Directory -Force -Path $SampleHeadDir | Out-Null
New-Item -ItemType Directory -Force -Path $SampleExerciseHeadDir | Out-Null
New-Item -ItemType Directory -Force -Path $PushJerkSampleHeadDir | Out-Null
New-Item -ItemType Directory -Force -Path $PressSpecialistDir | Out-Null
New-Item -ItemType Directory -Force -Path $PushJerkSpecialistDir | Out-Null

scp "$Server`:$RemoteRoot/runs/sttr/best_model.pt" (Join-Path $SttrDir "best_model.pt")
try {
    scp "$Server`:$RemoteRoot/runs/sttr_sample_supervised/best_model.pt" (Join-Path $SttrSampleSupervisedDir "best_model.pt")
    scp "$Server`:$RemoteRoot/runs/sttr_sample_supervised/train_summary.json" (Join-Path $SttrSampleSupervisedDir "train_summary.json")
    Write-Host "downloaded optional sample-supervised ST-TR model"
}
catch {
    Write-Warning "sttr_sample_supervised model was not downloaded. Train it on the server first with: python train_sttr_sample_supervised_from_code.py"
}
scp "$Server`:$RemoteRoot/runs/sample_error_head/best_model.pt" (Join-Path $SampleHeadDir "best_model.pt")
scp "$Server`:$RemoteRoot/runs/sample_error_head/train_summary.json" (Join-Path $SampleHeadDir "train_summary.json")

try {
    scp "$Server`:$RemoteRoot/runs/sample_exercise_head/best_model.pt" (Join-Path $SampleExerciseHeadDir "best_model.pt")
    scp "$Server`:$RemoteRoot/runs/sample_exercise_head/train_summary.json" (Join-Path $SampleExerciseHeadDir "train_summary.json")
    Write-Host "downloaded optional sample exercise head"
}
catch {
    Write-Warning "sample_exercise_head model was not downloaded. Train it on the server first with: python train_sample_exercise_head_from_code.py"
}

try {
    scp "$Server`:$RemoteRoot/runs/push_jerk_sample_head/best_model.pt" (Join-Path $PushJerkSampleHeadDir "best_model.pt")
    scp "$Server`:$RemoteRoot/runs/push_jerk_sample_head/train_summary.json" (Join-Path $PushJerkSampleHeadDir "train_summary.json")
    Write-Host "downloaded optional push jerk sample head"
}
catch {
    Write-Warning "push_jerk_sample_head model was not downloaded. Train it on the server first with: python train_push_jerk_sample_head_from_code.py"
}

try {
    scp "$Server`:$RemoteRoot/runs/press_specialist/best_model.pt" (Join-Path $PressSpecialistDir "best_model.pt")
    scp "$Server`:$RemoteRoot/runs/press_specialist/train_summary.json" (Join-Path $PressSpecialistDir "train_summary.json")
    Write-Host "downloaded optional press specialist model"
}
catch {
    Write-Warning "press_specialist model was not downloaded. Train it on the server first with: python train_press_specialist_from_code.py"
}

try {
    scp "$Server`:$RemoteRoot/runs/push_jerk_specialist/best_model.pt" (Join-Path $PushJerkSpecialistDir "best_model.pt")
    scp "$Server`:$RemoteRoot/runs/push_jerk_specialist/train_summary.json" (Join-Path $PushJerkSpecialistDir "train_summary.json")
    Write-Host "downloaded optional push jerk specialist model"
}
catch {
    Write-Warning "push_jerk_specialist model was not downloaded. Train it on the server first with: python train_push_jerk_specialist_from_code.py"
}

Write-Host "downloaded models to $ProjectRoot\runs"
