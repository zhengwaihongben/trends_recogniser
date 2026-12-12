@echo off
chcp 65001 >nul
rem Trend inference GUI: fund window / CSV -> Stage 1/2 -> segments and detail
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=C:\Users\user\anaconda3\envs\machine_learning\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -X utf8 tools\predict_gui.py %*
if errorlevel 1 pause
