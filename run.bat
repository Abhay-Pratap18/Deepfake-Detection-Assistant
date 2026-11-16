@echo off
title Deepfake Detection Assistant
color 0A
cls
echo.
echo  ============================================================
echo   Deepfake Detection Assistant
echo   University Project  ^|  PyTorch EfficientNet-B0
echo  ============================================================
echo.
cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python not found. Install Python 3.10+ and try again.
    pause & exit /b 1
)

echo  Starting Flask server...
echo.
echo  Open your browser at:  http://127.0.0.1:5000
echo.
echo  Press CTRL+C to stop the server.
echo  ============================================================
echo.
python app.py
pause
