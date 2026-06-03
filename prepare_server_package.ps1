$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PackageDir = Join-Path $ProjectRoot "server_project_package"
$ZipPath = Join-Path $ProjectRoot "server_project_package.zip"
$DesktopZipPath = Join-Path (Split-Path -Parent $ProjectRoot) "server_project_package.zip"

if (Test-Path $PackageDir) {
    Remove-Item -LiteralPath $PackageDir -Recurse -Force
}
if (Test-Path $ZipPath) {
    Remove-Item -LiteralPath $ZipPath -Force
}

New-Item -ItemType Directory -Path $PackageDir | Out-Null

$IncludeFiles = @(
    "*.py",
    "*.md",
    "*.txt",
    "*.yml",
    "*.sh"
)

foreach ($Pattern in $IncludeFiles) {
    Get-ChildItem -LiteralPath $ProjectRoot -Filter $Pattern -File |
        Copy-Item -Destination $PackageDir
}

$PreprocessingSrc = Join-Path $ProjectRoot "preprocessing"
$PreprocessingDst = Join-Path $PackageDir "preprocessing"
New-Item -ItemType Directory -Path $PreprocessingDst | Out-Null
Get-ChildItem -LiteralPath $PreprocessingSrc -File |
    Where-Object { $_.Name -in @("label_maps.json", "preprocessing_config.json", "PREPROCESSING_PIPELINE.md") } |
    Copy-Item -Destination $PreprocessingDst

Compress-Archive -Path (Join-Path $PackageDir "*") -DestinationPath $ZipPath -Force
if (-not (Test-Path -LiteralPath $ZipPath)) {
    throw "Zip was not created: $ZipPath"
}
Copy-Item -LiteralPath $ZipPath -Destination $DesktopZipPath -Force
Write-Host "created=$ZipPath"
Write-Host "copied=$DesktopZipPath"
