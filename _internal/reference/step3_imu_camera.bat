@echo off
setlocal
set "PYTHON_EXE=%~dp0..\envs\standalone_calibration\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"
"%PYTHON_EXE%" "%~dp0step3_imu_camera.py" %*
if errorlevel 1 pause
