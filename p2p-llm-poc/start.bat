@echo off
rem Browser Swarm PoC local launcher: serves this folder on http://localhost:8000 and opens the browser.
rem Close this window to stop the server.
chcp 65001 >nul
cd /d "%~dp0"
set PORT=8000
if not "%1"=="" set PORT=%1

where python >nul 2>nul
if errorlevel 1 (
  echo Python을 찾을 수 없습니다. https://www.python.org 에서 설치한 뒤 다시 실행하세요.
  pause
  exit /b 1
)

echo Browser Swarm PoC: http://localhost:%PORT%
echo 이 창을 닫으면 서버가 멈춥니다.
start "" "http://localhost:%PORT%/#overview"
python -m http.server %PORT% --bind 127.0.0.1
