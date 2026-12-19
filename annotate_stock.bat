@echo off
chcp 65001 >nul
rem 股票專用標注入口：使用 config.stock.toml，資料讀寫都在 data/stock/，不碰統一語料。
setlocal
cd /d "%~dp0"
set "TRENDSEG_CONFIG=config.stock.toml"
call "%~dp0annotate.bat" %*
set "RC=%ERRORLEVEL%"
endlocal & exit /b %RC%
