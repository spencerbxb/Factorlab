@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
  set "PY=py"
) else (
  where python >nul 2>nul
  if %ERRORLEVEL% NEQ 0 (
    echo Python was not found. Install Python 3.11+ from python.org.
    pause
    exit /b 1
  )
  set "PY=python"
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python environment...
  %PY% -m venv .venv
  if errorlevel 1 (pause & exit /b 1)
)
if not exist ".venv\.factorlab_installed" (
  echo Installing dependencies...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (pause & exit /b 1)
  echo OK>".venv\.factorlab_installed"
)
".venv\Scripts\python.exe" run.py
if errorlevel 1 pause
