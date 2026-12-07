@echo off
cd /d "%~dp0"
echo === PLER WA REACTION - REFERENCE BUILD ===
py -3.11 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 tidak ditemukan. Pastikan Python 3.11 terpasang.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo Membuat environment Python 3.11 khusus...
  py -3.11 -m venv .venv
  if errorlevel 1 goto error
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto error
pip install -r requirements.txt
if errorlevel 1 goto error
echo.
echo Menjalankan reaction filter. Model gesture akan diunduh saat pertama kali.
python reaction_filter.py
if errorlevel 1 goto error
goto end
:error
echo.
echo Ada error. Screenshot pesan di atas lalu kirim ke Pler.
:end
pause
