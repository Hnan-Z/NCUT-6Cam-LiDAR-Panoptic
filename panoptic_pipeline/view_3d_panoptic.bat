@echo off
chcp 65001 >nul
set KMP_DUPLICATE_LIB_OK=TRUE
set "PY_EXE=python"
if exist "D:\anaconda3\envs\lidar_gpu\python.exe" set "PY_EXE=D:\anaconda3\envs\lidar_gpu\python.exe"
if "%~1"=="" (
    echo Usage: view_3d_panoptic.bat ^<path_to_extracted_dataset_folder^>
    echo Example: view_3d_panoptic.bat D:\KITTI6Cam_Panoptic_Today_154918_Corridor38m
    pause
    exit /b 1
)
"%PY_EXE%" "%~dp0view_panoptic_3d.py" "%~1"
if errorlevel 1 pause
