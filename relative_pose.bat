@echo off
setlocal
set "PYTHON_EXE=%~dp0_internal\runtime\envs\standalone_calibration\Scripts\python.exe"
if not exist "%PYTHON_EXE%" call "%~dp0_internal\runtime\setup_environment.bat"
if not exist "%PYTHON_EXE%" exit /b 1
"%PYTHON_EXE%" -c "import cv2, numpy, scipy, yaml" >nul 2>nul
if errorlevel 1 call "%~dp0_internal\runtime\setup_environment.bat"
if errorlevel 1 exit /b 1
"%PYTHON_EXE%" "%~dp0_internal\launch.py" relative_pose %*
if errorlevel 1 (
  pause
  exit /b 1
)
