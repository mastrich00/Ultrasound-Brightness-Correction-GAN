@echo off
setlocal

cd /d "%~dp0"

echo [1/4] Installing UI/runtime dependencies...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo [2/4] Installing build tooling...
python -m pip install pyinstaller

echo [3/4] Verifying custom icon files...
if not exist packaging\windows\app_icon.ico (
  echo ERROR: Missing packaging\windows\app_icon.ico
  exit /b 1
)
if not exist packaging\windows\app_icon.png (
  echo ERROR: Missing packaging\windows\app_icon.png
  exit /b 1
)

echo [4/4] Building Windows executable (onedir, no-console)...
pyinstaller --noconfirm --clean --windowed --onedir --name UltrasoundQC ^
  --paths "%cd%" ^
  --collect-submodules models ^
  --collect-submodules utils ^
  --hidden-import models ^
  --hidden-import utils ^
  --hidden-import video_pipeline ^
  --icon packaging/windows/app_icon.ico ^
  --version-file packaging/windows/version_info.txt ^
  --add-data "packaging/windows/app_icon.png;packaging/windows" ^
  ui_inference.py

echo.
echo Build complete:
echo   dist\UltrasoundQC\UltrasoundQC.exe
echo.
pause
