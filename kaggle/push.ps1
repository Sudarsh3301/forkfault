# Upload the committed code as a private Kaggle dataset and push the fidelity notebook as a kernel on 2x T4.
#   powershell -File kaggle\push.ps1            (first run creates the dataset; later runs add a version)
param([string]$User = $env:KAGGLE_USERNAME, [string]$Message = "update", [string]$Notebook = "fidelity")
$ErrorActionPreference = "Stop"
if (-not $User) { throw "Set KAGGLE_USERNAME or pass -User <kaggle username>." }
$Root = Split-Path -Parent $PSScriptRoot
$Build = Join-Path $PSScriptRoot "build"
$Data = Join-Path $Build "dataset"; $Kern = Join-Path $Build "kernel"
New-Item -ItemType Directory -Force $Data, $Kern | Out-Null

git -C $Root -c core.autocrlf=false archive --format=tar.gz -o (Join-Path $Data "replay-qa.tgz") HEAD
@{ title = "replay-qa"; id = "$User/replay-qa"; licenses = @(@{ name = "other" }) } |
    ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Data "dataset-metadata.json") -Encoding ascii

$exists = (kaggle datasets list --mine -s replay-qa 2>$null | Select-String "$User/replay-qa ")
if ($exists) { kaggle datasets version -p $Data -m $Message }
else { kaggle datasets create -p $Data }

Get-ChildItem $Kern -Filter *.ipynb | Remove-Item -Force; Copy-Item (Join-Path $PSScriptRoot "$Notebook.ipynb") $Kern -Force
@{ id = "$User/replay-qa-$Notebook"; title = "replay-qa-$Notebook"; code_file = "$Notebook.ipynb";
   language = "python"; kernel_type = "notebook"; is_private = $true; enable_gpu = $true;
   enable_internet = $true; dataset_sources = @("$User/replay-qa"); competition_sources = @();
   kernel_sources = @() } | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Kern "kernel-metadata.json") -Encoding ascii
kaggle kernels push -p $Kern --accelerator NvidiaTeslaT4
Write-Host "status: kaggle kernels status $User/replay-qa-$Notebook"
Write-Host "output: kaggle kernels output $User/replay-qa-$Notebook -p out\kaggle"

