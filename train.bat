@echo off
chcp 65001 >nul
rem 訓練入口：固定使用 conda env machine_learning 的 Python 3.12。
rem 架構模式（未加 TRENDSEG_ALLOW_TRAIN=1）會直接拒絕並結束，不會訓練。
rem BLAS DLL 由 trendseg/_env.py 自動處理，這裡只要用對的 python 執行檔即可。
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=C:\Users\user\anaconda3\envs\machine_learning\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -X utf8 -m trendseg.train %*
if errorlevel 1 pause
