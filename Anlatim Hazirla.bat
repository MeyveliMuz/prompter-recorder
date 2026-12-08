@echo off
title Anlatim Hazirla
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" (echo venv bulunamadi: %PY% & pause & exit /b 1)
"%PY%" "%~dp0anlatim_hazirla.py" %*
echo.
pause
