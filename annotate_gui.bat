@echo off
chcp 65001 >nul
rem 趨勢標注入口：單一視窗完成 抓取 -> 標注 -> 驗證
rem 需要 conda env 的 Library\bin 才會載到 BLAS DLL；由 trendseg/_env.py 自動處理，
rem 所以這裡只要用對的 python 執行檔即可。
setlocal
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

rem 參數逐一加引號後轉發，避免含 & | < > 空白的參數被 cmd 重新解析。
set "ARGS="
:args_loop
if "%~1"=="" goto :args_done
set "ARGS=%ARGS% "%~1""
shift
goto :args_loop
:args_done

"%PYTHON%" -X utf8 annotate_gui.py %ARGS%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
endlocal & exit /b %RC%

:no_python
echo [ERROR] 找不到 Python：%PYTHON% 不存在，PATH 上也沒有 python。
pause
endlocal & exit /b 1

:bad_env
echo [ERROR] Python 環境不完整：%PYTHON% 無法 import numpy, pandas。
echo         請確認 conda env machine_learning 已安裝 requirements.txt，或設定 PYTHON 變數。
pause
endlocal & exit /b 1
