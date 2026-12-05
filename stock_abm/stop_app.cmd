@echo off
setlocal
set PORT=8504
set FOUND=0
for /f "tokens=5" %%a in ('netstat -ano ^| findstr LISTENING ^| findstr ":%PORT% "' ) do (
  taskkill /PID %%a /T /F >nul 2>&1
  set FOUND=1
)
if "%FOUND%"=="1" (echo Stopped dashboard on port %PORT%) else (echo No dashboard process found on port %PORT%)
pause
