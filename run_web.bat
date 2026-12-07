@echo off
title Face Recognition System - Web Dashboard
chcp 65001 >nul
cd /d "%~dp0"

echo ===================================================
echo   Starting Face Recognition Web Dashboard...
echo   URL: http://127.0.0.1:5000
echo ===================================================
echo.

py main.py --web

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Web server stopped with error code %errorlevel%.
    pause
)
