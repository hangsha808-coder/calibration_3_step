@echo off
setlocal
cd /d "%~dp0"

set "ENV_DIR=%~dp0envs\standalone_calibration"
set "ENV_PYTHON=%ENV_DIR%\Scripts\python.exe"
set "ENV_ARCHIVE=%~dp0standalone_calibration_env.zip"

if not exist "%ENV_PYTHON%" if exist "%ENV_ARCHIVE%" (
  echo Extracting bundled calibration environment...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%ENV_ARCHIVE%' -DestinationPath '%~dp0envs' -Force"
  if errorlevel 1 goto :failed
)

if exist "%ENV_PYTHON%" (
  "%ENV_PYTHON%" -c "import cv2, numpy, scipy, yaml" >nul 2>nul
  if not errorlevel 1 (
    echo Environment is ready.
    pause
    exit /b 0
  )
  echo Bundled environment needs to be rebuilt for this computer.
)

where py >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python Launcher was not found. Install 64-bit Python 3.12 first.
  pause
  exit /b 1
)

py -3.12 -c "import sys; assert sys.maxsize ^> 2**32" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] 64-bit Python 3.12 was not found.
  pause
  exit /b 1
)

py -3.12 -m venv --clear "%ENV_DIR%"
if errorlevel 1 goto :failed

if exist "%~dp0wheelhouse" (
  "%ENV_PYTHON%" -m pip install --no-index --find-links "%~dp0wheelhouse" -r "%~dp0requirements-runtime.txt"
) else (
  "%ENV_PYTHON%" -m pip install -r "%~dp0requirements-runtime.txt"
)
if errorlevel 1 goto :failed

echo.
echo Environment is ready. You can now use the BAT files in standalone_steps.
pause
exit /b 0

:failed
echo.
echo [ERROR] Environment setup failed.
pause
exit /b 1
