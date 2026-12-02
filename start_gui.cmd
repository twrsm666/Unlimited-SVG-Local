@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo [Unlimited SVG] Missing virtual environment. Run setup.ps1 first.
  pause
  exit /b 1
)
if defined UNLIMITED_SVG_MODEL_DIR (
  if not exist "%UNLIMITED_SVG_MODEL_DIR%\config.json" (
    echo [Unlimited SVG] Missing model in UNLIMITED_SVG_MODEL_DIR.
    pause
    exit /b 1
  )
) else (
  if not exist "model\config.json" (
    echo [Unlimited SVG] Missing model. Run download_model.ps1 first.
    pause
    exit /b 1
  )
)
start "Unlimited SVG Local" ".venv\Scripts\pythonw.exe" "app_gui.py"
