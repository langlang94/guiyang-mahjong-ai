@echo off
chcp 65001 >nul
title 贵阳捉鸡麻将 · 超级混合 AI 服务端
cd /d "%~dp0"

set "PY_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE=python"
)

echo ========================================================
echo   贵阳捉鸡麻将 · 超级混合 AI (神算引擎)
echo   正在启动本地 Web 服务: http://127.0.0.1:8765
echo   服务就绪后将自动打开浏览器，按 Ctrl+C 可停止服务
echo ========================================================
"%PY_EXE%" run.py serve --host 127.0.0.1 --port 8765 --open
pause
