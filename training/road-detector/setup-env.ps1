$ErrorActionPreference = 'Stop'
$taskEnvironment = Join-Path $PSScriptRoot '.venv'
$taskPython = Join-Path $taskEnvironment 'Scripts/python.exe'
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv is required. Install uv before running this setup script.'
}
if (-not (Test-Path -LiteralPath $taskPython)) {
    & uv venv --python 3.11 $taskEnvironment
    if ($LASTEXITCODE -ne 0) { throw 'Training environment creation failed.' }
}
& uv pip install --python $taskPython 'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu' --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed.' }
& uv pip install --python $taskPython -r (Join-Path $PSScriptRoot 'requirements-cpu.txt')
if ($LASTEXITCODE -ne 0) { throw 'Training dependency installation failed.' }
& uv pip check --python $taskPython
if ($LASTEXITCODE -ne 0) { throw 'Training dependency compatibility check failed.' }
& $taskPython (Join-Path $PSScriptRoot 'train.py') --check-env
if ($LASTEXITCODE -ne 0) { throw 'Training runtime verification failed.' }
