param(
    [switch]$SkipCorruptionCanary
)

$ErrorActionPreference = 'Stop'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$repositoryRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$manifestPath = Join-Path $PSScriptRoot 'patched_torch.toml'
$wheelName = 'torch-2.14.0a0+gitb1b3de0-cp312-cp312-win_amd64.whl'
$wheelPath = Join-Path $repositoryRoot ('.local-artifacts\pytorch\' + $wheelName)
$pythonPath = Join-Path $repositoryRoot '.venv\Scripts\python.exe'
$verifierPath = Join-Path $repositoryRoot 'scripts\verify_patched_torch.py'
$canaryPath = Join-Path $repositoryRoot 'experiments\compiler_reproducers\inductor_scalar_fusion_repro.py'
$uvPath = (Get-Command uv -ErrorAction Stop).Source

if (-not (Test-Path -LiteralPath $wheelPath -PathType Leaf)) {
    throw "Missing local patched-Torch wheel: $wheelPath"
}

Set-Location -LiteralPath $repositoryRoot
& $uvPath sync --locked --no-install-package torch
if ($LASTEXITCODE -ne 0) {
    throw "uv dependency synchronization failed with exit code $LASTEXITCODE"
}
& $pythonPath $verifierPath --manifest $manifestPath --wheel $wheelPath
if ($LASTEXITCODE -ne 0) {
    throw "patched-Torch wheel verification failed with exit code $LASTEXITCODE"
}
& $uvPath pip install --python $pythonPath --no-deps --reinstall $wheelPath
if ($LASTEXITCODE -ne 0) {
    throw "patched-Torch installation failed with exit code $LASTEXITCODE"
}
& $pythonPath $verifierPath --manifest $manifestPath --installed
if ($LASTEXITCODE -ne 0) {
    throw "installed patched-Torch verification failed with exit code $LASTEXITCODE"
}
if (-not $SkipCorruptionCanary) {
    & $pythonPath $canaryPath
    if ($LASTEXITCODE -ne 0) {
        throw "Inductor corruption canary failed with exit code $LASTEXITCODE"
    }
}
