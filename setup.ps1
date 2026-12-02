# Unlimited SVG Local 一键安装。
param([switch]$SkipModel)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
  Write-Host "[1/4] 创建 Python 3.12 虚拟环境"
  py -3.12 -m venv (Join-Path $root ".venv")
}

Write-Host "[2/4] 安装 CUDA 12.8 版 PyTorch（已实测 2.8.0）"
& $python -m pip install --upgrade pip
& $python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

Write-Host "[3/4] 安装其余依赖"
& $python -m pip install -r (Join-Path $root "requirements.txt")

if (-not $SkipModel) {
  Write-Host "[4/4] 下载 baidu/Unlimited-SVG 模型（约 6.7 GB，支持断点续传）"
  & (Join-Path $root "download_model.ps1")
} else {
  Write-Host "[4/4] 已跳过模型下载"
}

Write-Host "`n安装完成。运行 .\start_gui.cmd 打开图形界面。"
