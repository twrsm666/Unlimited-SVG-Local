# 打包成 exe（输出到 dist\UnlimitedSVG）
# 用法: powershell -ExecutionPolicy Bypass -File build.ps1
$root = $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
Set-Location $root

& $py -m PyInstaller --noconfirm --clean --name UnlimitedSVG --windowed --onedir `
  --icon (Join-Path $root "assets\app.ico") `
  --add-data "$root\assets\app.ico;assets" `
  --add-data "$root\images;images" `
  --collect-all torch --collect-all torchvision --collect-all transformers `
  --collect-all tokenizers --collect-all safetensors --collect-all huggingface_hub `
  --collect-all einops --collect-all addict --collect-all easydict --collect-all accelerate `
  --collect-submodules fastpath `
  --add-data "$root\fastpath\__init__.py;fastpath" `
  --add-data "$root\fastpath\decode.py;fastpath" `
  --add-data "$root\fastpath\model_patch.py;fastpath" `
  --add-data "$root\fastpath\vision_patch.py;fastpath" `
  --add-data "$root\fastpath\vision_bundle.py;fastpath" `
  --add-data "$root\fastpath\ort_backend.py;fastpath" `
  --hidden-import fastpath.decode `
  --hidden-import fastpath.vision_patch `
  --hidden-import fastpath.model_patch `
  --hidden-import transformers.models.llama.modeling_llama `
  --collect-all resvg_py `
  (Join-Path $root "app_gui.py")
