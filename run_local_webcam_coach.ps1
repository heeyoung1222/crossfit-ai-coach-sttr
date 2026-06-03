$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnvName = "crossfit-realtime"
$Python = Join-Path $env:USERPROFILE "anaconda3\envs\$EnvName\python.exe"

if (-not (Test-Path $Python)) {
    throw "Python not found at $Python. Run setup_local_realtime_env.ps1 first."
}

Set-Location $ProjectRoot
$env:PYTHONUTF8 = "1"
& $Python run_webcam_coach_from_code.py
