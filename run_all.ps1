Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root '.venv\Scripts\python.exe'

if (-not (Test-Path $python)) {
    throw "Python executable not found at $python"
}

Push-Location $root
try {
    & $python 'datasets/prepare_openstack_logs.py'
    & $python 'datasets/generate_kyc_records.py'
    & $python 'audit_pipeline/run_audit.py'
    & $python 'ai/anomaly_detection.py'
    & $python 'report_assets/figures/generate_figures.py'
    Write-Host 'Full pipeline completed successfully.'
} finally {
    Pop-Location
}