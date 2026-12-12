@echo off
chcp 65001 >nul
rem 跑全部測試：固定使用 conda env machine_learning 的 Python 3.12。
rem 測試是自製 check 收集器（非 pytest），通過時印 ALL PASS n/n。
setlocal enabledelayedexpansion
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=C:\Users\user\anaconda3\envs\machine_learning\python.exe"
rem 先驗證 Python 能載入 numpy/pandas；失敗就明確結束，不靜默降級到 PATH 上的 python。
if exist "%PYTHON%" goto :check_deps
where python >nul 2>&1
if errorlevel 1 goto :no_python
echo [WARN] 找不到 %PYTHON%，改用 PATH 上的 python（仍需通過 numpy/pandas 驗證）。
set "PYTHON=python"
:check_deps
"%PYTHON%" -c "import numpy, pandas" >nul 2>&1
if errorlevel 1 goto :bad_env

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
    endlocal & exit /b 1
)
echo ALL SUITES PASSED
endlocal & exit /b 0

:no_python
echo [ERROR] 找不到 Python：%PYTHON% 不存在，PATH 上也沒有 python。
pause
endlocal & exit /b 1

:bad_env
echo [ERROR] Python 環境不完整：%PYTHON% 無法 import numpy, pandas。
echo         請確認 conda env machine_learning 已安裝 requirements.txt，或設定 PYTHON 變數。
pause
endlocal & exit /b 1
