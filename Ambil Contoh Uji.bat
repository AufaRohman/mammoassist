@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title MammoAssist - Ambil Contoh Uji
if not exist ".venv\Scripts\python.exe" (
    echo  [!] Jalankan "Jalankan Aplikasi.bat" terlebih dahulu untuk memasang paket.
    pause
    exit /b 1
)
echo.
echo  ==================================================
echo    Ambil contoh kasus uji untuk dicoba di Analisis
echo  ==================================================
echo.
echo  Mengambil 5 kasus jinak + 5 kasus ganas dari DATA UJI RESMI CBIS-DDSM
echo  (tidak pernah dipakai melatih model) ke folder contoh_uji.
echo.
echo  Seret folder hasil ekstrak CBIS-DDSM ke jendela ini lalu tekan Enter.
echo  Atau langsung tekan Enter untuk mencari otomatis di folder Downloads.
echo.
set "SRC="
set /p "SRC=  Folder CBIS-DDSM: "
echo.
rem Tanpa blok kurung agar path yang mengandung tanda kurung, mis. "cbis (1)", tetap aman
if not defined SRC goto auto
".venv\Scripts\python.exe" -m core.sample_cases "%SRC:"=%" %*
goto done
:auto
".venv\Scripts\python.exe" -m core.sample_cases %*
:done
echo.
if exist "contoh_uji" start "" "contoh_uji"
pause
