@echo off
title Ses Temizleyici
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" (echo venv bulunamadi: %PY% & pause & exit /b 1)
"%PY%" "%~dp0ses_temizle.py" %*
echo.
pause
