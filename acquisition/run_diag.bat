@echo off
chcp 65001 >nul
set "PY_EXE=python"
if exist "D:\anaconda3\envs\lidar_env\python.exe" set "PY_EXE=D:\anaconda3\envs\lidar_env\python.exe"
"%PY_EXE%" "%~dp0cli_acquire.py" diag
pause
