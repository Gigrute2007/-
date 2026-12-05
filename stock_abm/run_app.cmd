@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. Please run: python -m venv .venv
  pause
  exit /b 1
)
echo Starting stock_abm dashboard at http://127.0.0.1:8504 ...
start "" http://127.0.0.1:8504
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8504 --server.address 127.0.0.1 --server.headless true --server.showEmailPrompt false --browser.gatherUsageStats false --server.fileWatcherType none
pause
