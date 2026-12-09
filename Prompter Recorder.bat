@echo off
title Prompter Recorder
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" (echo venv bulunamadi: %PY% & pause & exit /b 1)
echo Prompter Recorder calisiyor. Studyo penceresini kapatinca bu pencere de kapanir.
"%PY%" "%~dp0anlatim_studyosu.py" %*
if errorlevel 1 (echo. & echo Bir hata olustu, yukaridaki mesaja bak. & pause)
