@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title MammoAssist - Siapkan CBIS-DDSM
if not exist ".venv\Scripts\python.exe" (
    echo  [!] Jalankan "Jalankan Aplikasi.bat" terlebih dahulu untuk memasang paket.
    pause
    exit /b 1
)
echo.
echo  ==================================================
echo    Menyiapkan dataset CBIS-DDSM untuk MammoAssist
echo  ==================================================
echo.
echo  Sebelum lanjut:
echo   1. Tutup jendela hitam MammoAssist jika sedang berjalan.
echo   2. Unduh dan ekstrak CBIS-DDSM dari Kaggle:
echo      kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset
echo.
echo  Data dan model lama TIDAK dihapus, hanya dipindahkan ke folder
echo  data_lama_TANGGAL dan models_lama_TANGGAL di folder ini.
echo.
echo  Seret folder hasil ekstrak CBIS-DDSM ke jendela ini lalu tekan Enter.
echo  Atau langsung tekan Enter untuk mencari otomatis di folder Downloads.
echo.
set "SRC="
set /p "SRC=  Folder CBIS-DDSM: "
echo.
rem Tanpa blok kurung agar path yang mengandung tanda kurung, mis. "cbis (1)", tetap aman
if not defined SRC goto auto
".venv\Scripts\python.exe" -m core.cbis_ddsm "%SRC:"=%" %*
goto done
:auto
".venv\Scripts\python.exe" -m core.cbis_ddsm %*
:done
echo.
pause
