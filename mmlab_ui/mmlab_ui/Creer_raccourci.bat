@echo off
rem Cree les raccourcis MMLab (Bureau + menu Demarrer) avec la vraie icone. Sans argument : cherche tout seul le Python qui a PySide6.
cd /d "%~dp0"
if not "%~1"=="" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\creer_raccourci.ps1" -Python "%~1"
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\creer_raccourci.ps1"
)
echo.
pause
