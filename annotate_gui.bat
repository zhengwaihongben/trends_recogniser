@echo off
chcp 65001 >nul
rem 趨勢標注入口：單一視窗完成 抓取 -> 標注 -> 驗證
rem 需要 conda env 的 Library\bin 才會載到 BLAS DLL；由 trendseg/_env.py 自動處理，
rem 所以這裡只要用對的 python 執行檔即可。
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=C:\Users\user\anaconda3\envs\machine_learning\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -X utf8 annotate_gui.py %*
if errorlevel 1 pause
