@echo off
rem ============================================================
rem  Flux Studio launcher - starts the platform with NO window
rem  (uses ComfyUI's venv python; logs go to logs\studio.log)
rem ============================================================
setlocal
set "PY=C:\Users\louis\ComfyUI\venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=C:\Users\louis\ComfyUI\venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [Flux Studio] Could not find a Python interpreter.
  pause
  exit /b 1
)
rem stop a previous instance if one is running
if exist "%~dp0studio.pid" (
  for /f "usebackq" %%p in ("%~dp0studio.pid") do taskkill /PID %%p /F >nul 2>&1
  del "%~dp0studio.pid" >nul 2>&1
)
start "" "%PY%" "%~dp0server.py"
echo Flux Studio is starting...
echo   UI:      http://127.0.0.1:8777
echo   Logs:    %~dp0logs\studio.log
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8777"
endlocal