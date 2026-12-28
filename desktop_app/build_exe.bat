@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ========================================================================
echo   YOLOv8 DSR Studio — Standalone Windows .exe Builder (PyInstaller)
echo ========================================================================

where python >nul 2>&1
if errorlevel 1 (
  echo [INFO] Python not found — attempting install via winget...
  winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
  if errorlevel 1 (
    echo [ERROR] Could not auto-install Python. Install Python 3.12 from https://www.python.org/downloads/ and check "Add Python to PATH".
    pause
    exit /b 1
  )
  set "PATH=%LocalAppData%\Programs\Python\Python312;%LocalAppData%\Programs\Python\Python312\Scripts;%PATH%"
)

echo [1/3] Checking/installing runtime dependencies + PyInstaller...
python -c "import cv2, numpy, PIL, ultralytics, torch, torchvision, tkinter" >nul 2>&1
if errorlevel 1 (
  python -m pip install -r requirements.txt
  if errorlevel 1 ( pause & exit /b 1 )
)
python -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
  python -m pip install --upgrade pyinstaller
  if errorlevel 1 ( pause & exit /b 1 )
)

echo [2/3] Verifying required assets and model weights...
if not exist "weights\best.pt" (
  echo [ERROR] Missing weights\best.pt
  pause
  exit /b 1
)
if not exist "assets\app_icon.ico" (
  echo [ERROR] Missing assets\app_icon.ico
  pause
  exit /b 1
)

echo [3/3] Building dist\YOLOv8_DSR_Studio\YOLOv8_DSR_Studio.exe ...
python -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --windowed ^
  --name "YOLOv8_DSR_Studio" ^
  --icon "assets\app_icon.ico" ^
  --add-data "assets;assets" ^
  --add-data "weights;weights" ^
  --collect-data ultralytics ^
  --hidden-import "realtime_bottle_pose2" ^
  --hidden-import "ultralytics" ^
  --hidden-import "PIL._tkinter_finder" ^
  --exclude-module pytest ^
  --exclude-module IPython ^
  --exclude-module notebook ^
  --exclude-module jupyter ^
  bottle_pose_gui.py

if errorlevel 1 (
  echo [ERROR] PyInstaller build failed.
  pause
  exit /b 1
)

if not exist "dist\YOLOv8_DSR_Studio\outputs" mkdir "dist\YOLOv8_DSR_Studio\outputs"
copy /Y "Launch_Desktop_Studio.bat" "dist\YOLOv8_DSR_Studio\Launch_Studio.bat" >nul 2>&1

echo.
echo ========================================================================
echo   [DONE] Standalone portable app ready at:
echo          dist\YOLOv8_DSR_Studio\YOLOv8_DSR_Studio.exe
echo   Copy/zip the entire "dist\YOLOv8_DSR_Studio" folder to ANY Windows PC
echo   and double-click YOLOv8_DSR_Studio.exe (no Python install required!).
echo ========================================================================
pause
