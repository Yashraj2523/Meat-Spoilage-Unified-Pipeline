@echo off
title MeatScan Unified Pipeline Launcher
color 0A

echo.
echo  ==========================================
echo   MeatScan Unified Pipeline
echo   CNN Prediction + MobileNetV2 GradCAM
echo  ==========================================
echo.

:: ─── Locate project root (same folder as this .bat) ───
set "PROJECT_DIR=%~dp0"
set "BACKEND_DIR=%PROJECT_DIR%backend"
set "FRONTEND_DIR=%PROJECT_DIR%frontend"
set "MODELS_DIR=%PROJECT_DIR%models"

:: ─── Check Python ───────────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python not found. Please install Python 3.9+ and add it to PATH.
    pause
    exit /b 1
)
echo  [OK] Python found.

:: ─── Check pip packages (fast check) ───────────────────
echo  [INFO] Checking required packages...
python -c "import fastapi, uvicorn, tensorflow, cv2" >nul 2>&1
if errorlevel 1 (
    echo  [INFO] Some packages are missing. Installing from requirements.txt...
    pip install -r "%BACKEND_DIR%\requirements.txt"
    if errorlevel 1 (
        echo  [ERROR] Package installation failed. Check your internet connection.
        pause
        exit /b 1
    )
    echo  [OK] Packages installed.
) else (
    echo  [OK] All packages present.
)

:: ─── Check model files ─────────────────────────────────
if not exist "%MODELS_DIR%\meat_freshness_model.h5" (
    echo.
    echo  [ERROR] meat_freshness_model.h5 not found in models\ folder.
    echo  Please copy it from the original CNN project's backend\ folder.
    echo.
    pause
    exit /b 1
)
if not exist "%MODELS_DIR%\mobilenet_v2_meat_freshness_new.h5" (
    echo.
    echo  [ERROR] mobilenet_v2_meat_freshness_new.h5 not found in models\ folder.
    echo  Please copy it from the original MobileNetV2 project folder.
    echo.
    pause
    exit /b 1
)
echo  [OK] Both model files found.

:: ─── Start FastAPI backend ─────────────────────────────
echo.
echo  [INFO] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "MeatScan Backend" cmd /k "cd /d "%BACKEND_DIR%" && uvicorn main:app --host 127.0.0.1 --port 8000 --reload"

:: ─── Wait for backend to be ready ──────────────────────
echo  [INFO] Waiting for backend to initialise (models are loading)...
:wait_loop
timeout /t 3 /nobreak >nul
python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/')" >nul 2>&1
if errorlevel 1 goto wait_loop
echo  [OK] Backend is ready.

:: ─── Open frontend in default browser ──────────────────
echo  [INFO] Opening MeatScan interface in your browser...
start "" "%FRONTEND_DIR%\index.html"

echo.
echo  ==========================================
echo   MeatScan is running!
echo   Backend : http://127.0.0.1:8000
echo   Frontend: %FRONTEND_DIR%\index.html
echo  ==========================================
echo.
echo  Close the "MeatScan Backend" window to stop the server.
echo  Press any key to exit this launcher...
pause >nul
