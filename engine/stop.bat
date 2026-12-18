@echo off
for /f "tokens=5" %%p in ('netstat -aon ^| findstr ":5051" ^| findstr "LISTENING"') do taskkill /f /pid %%p >nul 2>&1
echo MiLoom server stopped.
exit
