@echo off
cd /d "%~dp0"
if not exist logs mkdir logs
if not exist outputs mkdir outputs
if not exist config.json (
  echo config.json not found. Copy config.example.json to config.json and set your endpoint first.
  pause
  exit /b 1
)
netstat -ano | findstr ":5051" | findstr "LISTENING" >nul
if errorlevel 1 (
  start "MiLoom Server" /min cmd /c "python app.py >> logs\server.log 2>&1"
  timeout /t 3 >nul
)
start "" http://127.0.0.1:5051/
exit /b 0
