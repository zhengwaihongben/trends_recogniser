@echo off
chcp 65001 >nul
rem 舊的命令列問答流程（annotate.py）保留在這裡。
rem 日常請用 annotate.bat / annotate_gui.bat 的圖形啟動窗。
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=C:\Users\user\anaconda3\envs\machine_learning\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -X utf8 annotate.py %*
pause
