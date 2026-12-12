@echo off
chcp 65001 >nul
rem 跑全部測試：固定使用 conda env machine_learning 的 Python 3.12。
rem 測試是自製 check 收集器（非 pytest），通過時印 ALL PASS n/n。
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=C:\Users\user\anaconda3\envs\machine_learning\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
setlocal enabledelayedexpansion
set "FAILED="
for %%f in (tests\test_*.py) do (
    echo === %%~nxf ===
    "%PYTHON%" -X utf8 "%%f"
    if errorlevel 1 set "FAILED=!FAILED! %%~nxf"
)
echo.
if defined FAILED (
    echo FAILED:!FAILED!
    pause
    exit /b 1
)
echo ALL SUITES PASSED
