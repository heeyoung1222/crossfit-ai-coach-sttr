$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnvName = "crossfit-realtime"
$Python = Join-Path $env:USERPROFILE "anaconda3\envs\$EnvName\python.exe"

if (-not (Test-Path $Python)) {
    throw "Python not found at $Python. Run setup_local_realtime_env.ps1 first."
}

Set-Location $ProjectRoot
$env:PYTHONUTF8 = "1"
$env:WEB_COACH_EXERCISE_OVERRIDE = "0"
$env:WEB_COACH_LOWER_BODY_OVERRIDE = "1"
$env:WEB_COACH_PRESS_OVERRIDE = "0"
$env:WEB_COACH_SEATED_PRESS_OVERRIDE = "1"
$env:WEB_COACH_SAMPLE_EXERCISE_HEAD = "1"
$env:WEB_COACH_PRESS_SPECIALIST = "0"
$env:WEB_COACH_PUSH_JERK_SAMPLE_HEAD = "0"
$env:WEB_COACH_PUSH_JERK_SPECIALIST = "0"
Write-Host "Open http://127.0.0.1:7860 after the server starts."
& $Python run_web_coach_from_code.py
