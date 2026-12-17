@echo off
chcp 65001 >nul
set KMP_DUPLICATE_LIB_OK=TRUE
set "PY_EXE=python"
if exist "D:\anaconda3\envs\lidar_gpu\python.exe" set "PY_EXE=D:\anaconda3\envs\lidar_gpu\python.exe"
"%PY_EXE%" "%~dp0panoptic_gui.py" %*
if errorlevel 1 pause
