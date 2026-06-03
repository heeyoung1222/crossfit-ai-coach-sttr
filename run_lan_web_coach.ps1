$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnvName = "crossfit-realtime"
$Python = Join-Path $env:USERPROFILE "anaconda3\envs\$EnvName\python.exe"
$Port = "7860"

if (-not (Test-Path $Python)) {
    throw "Python not found at $Python. Run setup_local_realtime_env.ps1 first."
}

$cryptoCheck = & $Python -c "import cryptography" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing cryptography for HTTPS LAN webcam access..."
    & $Python -m pip install cryptography
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install cryptography. Run: `"$Python`" -m pip install cryptography"
    }
}

Set-Location $ProjectRoot
$env:PYTHONUTF8 = "1"
$env:WEB_COACH_HOST = "0.0.0.0"
$env:WEB_COACH_PORT = $Port
$env:WEB_COACH_SSL = "adhoc"
$env:WEB_COACH_EXERCISE_OVERRIDE = "0"
$env:WEB_COACH_LOWER_BODY_OVERRIDE = "1"
$env:WEB_COACH_PRESS_OVERRIDE = "0"
$env:WEB_COACH_SEATED_PRESS_OVERRIDE = "1"
$env:WEB_COACH_SAMPLE_EXERCISE_HEAD = "1"
$env:WEB_COACH_PRESS_SPECIALIST = "0"
$env:WEB_COACH_PUSH_JERK_SAMPLE_HEAD = "0"
$env:WEB_COACH_PUSH_JERK_SPECIALIST = "0"

$ips = Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown" } |
    Select-Object -ExpandProperty IPAddress

Write-Host "Open https://127.0.0.1:$Port on this computer."
foreach ($ip in $ips) {
    Write-Host "Open https://$ip`:$Port from another computer on the same network."
}
Write-Host "If Windows Firewall asks, allow Python on private networks."
Write-Host "The browser may show a certificate warning; choose Advanced / Proceed for this local demo."

& $Python run_web_coach_from_code.py
