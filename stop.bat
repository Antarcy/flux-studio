@echo off
rem ============================================================
rem  Flux Studio stopper - stops the platform (and the engine
rem  it started, if any). Never touches a ComfyUI you started
rem  yourself.
rem ============================================================
setlocal
set "PIDFILE=%~dp0studio.pid"
if exist "%PIDFILE%" (
  for /f "usebackq" %%p in ("%PIDFILE%") do (
    taskkill /PID %%p /T /F >nul 2>&1
    echo Flux Studio stopped.
  )
  del "%PIDFILE%" >nul 2>&1
) else (
  echo Flux Studio is not running.
)
endlocal