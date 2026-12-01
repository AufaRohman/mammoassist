@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title MammoAssist - Latih Model
if not exist ".venv\Scripts\python.exe" (
    echo  [!] Jalankan "Jalankan Aplikasi.bat" terlebih dahulu untuk memasang paket.
    pause
    exit /b 1
)
echo  Melatih model dari folder data\normal, data\benign, data\malignant
echo  (Pelatihan juga bisa dilakukan dari menu "Latih Model" di aplikasi.)
echo.
".venv\Scripts\python.exe" -m core.training %*
echo.
pause
