# Run before every Kaggle push. Needs WSL, Ollama with qwen3:1.7b, and the local tau2 env.
#   powershell -File kaggle\preflight.ps1 [-Repo <dir>] [-Notebook <path, relative to -Repo>]
param([string]$Repo = (Split-Path -Parent $PSScriptRoot), [string]$Notebook = "kaggle\fidelity.ipynb",
      [string]$Python = $env:TAU2_PYTHON)
if (-not $Python) { $Python = Join-Path (Split-Path -Parent $PSScriptRoot) "local\tau2-env\Scripts\python.exe" }
if (-not (Test-Path $Python)) { throw "tau2 env python not found: $Python. Set TAU2_PYTHON or pass -Python." }
$env:PYTHONUTF8 = "1"
& $Python (Join-Path $PSScriptRoot "preflight.py") (Resolve-Path $Repo).Path $Notebook
exit $LASTEXITCODE
