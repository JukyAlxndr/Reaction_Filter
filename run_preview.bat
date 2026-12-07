@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Jalankan install_and_run.bat dulu untuk instal library.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python reaction_filter.py --preview
pause
