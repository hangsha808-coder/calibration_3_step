@echo off
setlocal
set "PYTHON_EXE=%~dp0_internal\runtime\envs\standalone_calibration\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo Python environment missing. Run _internal\runtime\setup_environment.bat first.
  pause
  exit /b 1
)
"%PYTHON_EXE%" "%~dp0_internal\launch.py" relative_pose %*
if errorlevel 1 (
  pause
  exit /b 1
)
