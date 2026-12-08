@echo off
rem Construit MMLab.exe (dossier dist\MMLab) puis cree les raccourcis. Usage : Construire_exe.bat [chemin\vers\python.exe]
setlocal
cd /d "%~dp0"
set "PY=%~1"
if "%PY%"=="" set "PY=python"
echo Python utilise : %PY%
"%PY%" -c "import PySide6" 2>nul
if errorlevel 1 (
  echo.
  echo PySide6 est absent de ce Python. Lance d'abord :  "%PY%" -m pip install PySide6 keyring
  goto fin
)
"%PY%" -m pip install --upgrade pyinstaller
if errorlevel 1 goto fin
"%PY%" -m PyInstaller --noconfirm --clean --windowed --onedir --name MMLab --icon assets\mmlab.ico ^
  --add-data "mmlab_gui\bridge;mmlab_gui\bridge" --add-data "mmlab_gui\data;mmlab_gui\data" --add-data "assets;assets" ^
  --hidden-import keyring.backends.Windows mmlab_entry.py
if errorlevel 1 goto fin
echo.
echo Executable pret : dist\MMLab\MMLab.exe
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\creer_raccourci.ps1" -Mode exe
:fin
echo.
pause
