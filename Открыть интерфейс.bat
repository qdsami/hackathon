@echo off
chcp 65001 >nul
cd /d "%~dp0"
title ReqMind AI
if not exist ".venv\Scripts\python.exe" (
  echo [ReqMind AI] Не найдено окружение .venv. Установите зависимости по инструкции в README.md
  pause
  exit /b 1
)
echo [ReqMind AI] Запуск веб-интерфейса. Браузер откроется автоматически.
echo [ReqMind AI] Не закрывайте это окно, пока работаете с интерфейсом.
".venv\Scripts\python.exe" -m reqmind ui
pause
