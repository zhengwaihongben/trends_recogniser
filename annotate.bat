@echo off
chcp 65001 >nul
rem 預設入口改成圖形啟動窗（抓取 / 標注 / 驗證都在同一個視窗裡）。
rem 想用舊的命令列問答流程，請執行 annotate_cli.bat。
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=C:\Users\user\anaconda3\envs\machine_learning\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -X utf8 annotate_gui.py %*
if errorlevel 1 pause
