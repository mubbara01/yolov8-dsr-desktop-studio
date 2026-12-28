@echo off
setlocal EnableExtensions
cd /d "%~dp0"

REM 1. If standalone .exe is right here (bundled mode), launch it directly — zero setup needed!
if exist "YOLOv8_DSR_Studio.exe" (
  start "" "YOLOv8_DSR_Studio.exe"
  exit /b 0
)
if exist "dist\YOLOv8_DSR_Studio\YOLOv8_DSR_Studio.exe" (
  start "" "dist\YOLOv8_DSR_Studio\YOLOv8_DSR_Studio.exe"
  exit /b 0
)

REM 2. Source-folder mode: auto-install Python + packages if missing on a new laptop!
where python >nul 2>&1
if errorlevel 1 (
  echo [INFO] Python is not installed on this PC. Trying automatic install via winget...
  where winget >nul 2>&1
  if not errorlevel 1 (
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
  ) else (
    echo [INFO] winget not available — downloading official Python 3.12 installer...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe' -OutFile '%TEMP%\python_setup.exe'"
    if exist "%TEMP%\python_setup.exe" (
      "%TEMP%\python_setup.exe" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0
      del /q "%TEMP%\python_setup.exe" >nul 2>&1
    )
  )
  set "PATH=%LocalAppData%\Programs\Python\Python312;%LocalAppData%\Programs\Python\Python312\Scripts;%PATH%"
  where python >nul 2>&1
  if errorlevel 1 (
    echo [ERROR] Automatic Python installation failed. Please install Python 3.12 manually from https://www.python.org/downloads/ and check "Add Python to PATH".
    pause
    exit /b 1
  )
)

REM 3. Create isolated .venv and install dependencies on first run
if not exist ".venv\Scripts\python.exe" (
  echo [INFO] Creating local environment (.venv)...
  python -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Could not create virtual environment.
    pause
    exit /b 1
  )
)

set "PYEXE=%~dp0.venv\Scripts\python.exe"
"%PYEXE%" -c "import cv2, numpy, PIL, ultralytics, torch, tkinter" >nul 2>&1
if errorlevel 1 (
  echo [INFO] Installing required AI/CV packages (first run only, may take a few minutes)...
  "%PYEXE%" -m pip install --upgrade pip
  "%PYEXE%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] Package installation failed. Check internet connection and try again.
    pause
    exit /b 1
  )
)

echo [INFO] Launching YOLOv8 DSR Studio...
start "" "%~dp0.venv\Scripts\pythonw.exe" bottle_pose_gui.py
exit /b 0
