@echo off
title Face Recognition System - Desktop GUI
chcp 65001 >nul
cd /d "%~dp0"

echo ===================================================
echo   Starting Face Recognition Desktop Application...
echo ===================================================
echo.

py main.py --gui

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Application exited with error code %errorlevel%.
    pause
)
