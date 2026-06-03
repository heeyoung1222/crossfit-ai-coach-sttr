$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Conda = Join-Path $env:USERPROFILE "anaconda3\Scripts\conda.exe"
$EnvName = "crossfit-realtime"
$Python = Join-Path $env:USERPROFILE "anaconda3\envs\$EnvName\python.exe"

if (-not (Test-Path $Conda)) {
    throw "Conda not found at $Conda"
}

& $Conda run -n $EnvName python -m pip install --upgrade pip
& $Conda run -n $EnvName python -m pip install --force-reinstall -r (Join-Path $ProjectRoot "requirements_realtime.txt")
$env:PYTHONUTF8 = "1"
if (Test-Path $Python) {
    & $Python (Join-Path $ProjectRoot "check_local_webcam_ready.py")
}
