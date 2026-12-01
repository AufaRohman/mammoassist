@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title MammoAssist
echo.
echo  ==================================================
echo    MammoAssist - Analisis Mamografi Berbantuan AI
echo  ==================================================
echo.

rem ---- 1. Cari Python. Utamakan versi yang paling teruji, lalu versi apa pun yang terpasang
set "PY="
for %%V in (3.12 3.11 3.13 3.10) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
    )
)
if not defined PY (
    py -3 -c "import sys" >nul 2>nul && set "PY=py -3"
)
if not defined PY (
    python -c "import sys" >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo  [!] Python tidak ditemukan.
    echo      Pasang Python 3.12 dari https://www.python.org/downloads/
    echo      dan centang "Add python.exe to PATH" saat instalasi.
    echo.
    pause
    exit /b 1
)
%PY% -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,9) else 1)"
if errorlevel 1 (
    echo  [!] Versi Python terlalu lama. Gunakan Python 3.10 atau lebih baru.
    %PY% --version
    pause
    exit /b 1
)
for /f "delims=" %%I in ('%PY% --version') do set "PYVER=%%I"
echo  Memakai %PYVER%
%PY% -c "import sys; sys.exit(0 if sys.version_info[:2] <= (3,13) else 1)"
if errorlevel 1 (
    echo  Catatan: versi ini sangat baru. Jika pemasangan paket gagal,
    echo  pasang juga Python 3.12, hapus folder .venv, lalu jalankan ulang file ini.
)
echo.

rem ---- 2. Lingkungan virtual (sekali saja)
if not exist ".venv\Scripts\python.exe" (
    echo  [1/2] Membuat lingkungan Python khusus aplikasi...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo  [!] Gagal membuat lingkungan virtual.
        pause
        exit /b 1
    )
)
set "VPY=.venv\Scripts\python.exe"

rem ---- 3. Paket inti (dipasang ulang hanya bila requirements.txt berubah)
fc /b requirements.txt ".venv\requirements.installed" >nul 2>nul
if errorlevel 1 (
    echo  [2/2] Memasang paket inti. Pertama kali butuh internet dan beberapa menit...
    "%VPY%" -m pip install --upgrade pip >nul
    "%VPY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo  [!] Gagal memasang paket. Periksa koneksi internet lalu jalankan ulang file ini.
        pause
        exit /b 1
    )
    copy /y requirements.txt ".venv\requirements.installed" >nul
)

rem ---- 4. Jalankan aplikasi
echo.
echo  Membuka aplikasi di browser: http://127.0.0.1:5000
echo  Biarkan jendela ini tetap terbuka. Tutup jendela ini untuk menghentikan aplikasi.
echo.
"%VPY%" app.py
if errorlevel 1 (
    echo.
    echo  [!] Aplikasi berhenti karena kesalahan. Lihat pesan di atas.
    echo      Jika port 5000 sedang dipakai, tutup aplikasi lain atau atur variabel MAMMOASSIST_PORT.
)
pause
