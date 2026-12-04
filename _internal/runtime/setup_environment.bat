@echo off
setlocal
cd /d "%~dp0"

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

if not exist "envs\standalone_calibration\Scripts\python.exe" (
  py -3.12 -m venv "envs\standalone_calibration"
  if errorlevel 1 goto :failed
)

"envs\standalone_calibration\Scripts\python.exe" -m pip install --no-index --find-links "%~dp0wheelhouse" -r "%~dp0requirements-runtime.txt"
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
