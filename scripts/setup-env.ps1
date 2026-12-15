param([string]$Root = 'D:\HERA-tools')
$ErrorActionPreference = 'Stop'
if (-not [IO.Path]::IsPathRooted($Root)) { throw "Pass an absolute path to -Root" }
$prefix = Join-Path $Root 'envs\hera'
$command = Get-Command conda.exe -ErrorAction SilentlyContinue
$conda = @($env:CONDA_EXE, $command.Source, "$Root\miniforge3\Scripts\conda.exe", 'D:\Miniforge3\Scripts\conda.exe', 'D:\Miniconda3\Scripts\conda.exe', "$HOME\Miniforge3\Scripts\conda.exe","$HOME\miniconda3\Scripts\conda.exe","$HOME\anaconda3\Scripts\conda.exe") |
    Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
if (-not $conda) { throw "Install Miniforge3 for Windows x86_64 in D:\Miniforge3 and run this script again. https://github.com/conda-forge/miniforge/releases" }
$env:CONDA_PKGS_DIRS = Join-Path $Root 'conda-pkgs'
$env:PIP_CACHE_DIR = Join-Path $Root 'pip-cache'
$env:TEMP = Join-Path $Root 'temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP,$env:PIP_CACHE_DIR,$env:CONDA_PKGS_DIRS | Out-Null
if (-not (Test-Path -LiteralPath "$prefix\python.exe")) {
    & $conda create -y --override-channels -c conda-forge --prefix $prefix python=3.11 pip
    if ($LASTEXITCODE -ne 0) { throw "Conda creation failed" }
}
function Invoke-HeraPython {
    & $conda run --no-capture-output --prefix $prefix python @args
    if ($LASTEXITCODE -ne 0) { throw 'Environment setup failed' }
}
Invoke-HeraPython -c "import sys; assert sys.version_info[:2] == (3,11)"
Invoke-HeraPython -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
Invoke-HeraPython -m pip install -r "$PSScriptRoot\..\requirements.txt"
Invoke-HeraPython -m pip check
Invoke-HeraPython -c "import torch,monai,nibabel,SimpleITK;print(torch.__version__,monai.__version__,nibabel.__version__,SimpleITK.Version_VersionString()); assert torch.cuda.is_available()"
Write-Output "Ready. In a Conda shell, run conda activate $prefix"
