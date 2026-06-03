$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Conda = Join-Path $env:USERPROFILE "anaconda3\Scripts\conda.exe"
$EnvName = "crossfit-realtime"

if (-not (Test-Path $Conda)) {
    throw "Conda not found at $Conda"
}

$envList = & $Conda env list
if ($envList -notmatch "^\s*$EnvName\s") {
    & $Conda create -y -n $EnvName python=3.11
}

& $Conda run -n $EnvName python -m pip install --upgrade pip
& $Conda run -n $EnvName python -m pip install -r (Join-Path $ProjectRoot "requirements_realtime.txt")

Write-Host "ready: conda activate $EnvName"
