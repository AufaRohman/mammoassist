@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title MammoAssist - Buat Aset Motion
if not exist ".venv\Scripts\python.exe" (
    echo  [!] Jalankan "Jalankan Aplikasi.bat" terlebih dahulu untuk memasang paket.
    pause
    exit /b 1
)
echo.
echo  ==================================================
echo    Membuat aset untuk motion (Remotion)
echo  ==================================================
echo.
echo  Aset diambil dari pemeriksaan di aplikasi + contoh sintetis jinak/ganas.
echo  Analisis dulu gambar yang ingin dipakai di menu Analisis (catat "ID #").
echo.
echo  Ketik ID pemeriksaan dipisah spasi (mis. 12 15),
echo  atau langsung tekan Enter untuk memakai pemeriksaan terakhir.
echo.
set "IDS="
set /p "IDS=  ID pemeriksaan: "
echo.
if not defined IDS goto latest
".venv\Scripts\python.exe" -m core.motion_assets --exam %IDS%
goto done
:latest
".venv\Scripts\python.exe" -m core.motion_assets
:done
echo.
if exist "aset_motion" start "" "aset_motion"
pause
