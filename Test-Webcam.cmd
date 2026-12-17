@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\curveguard.ready" (
  echo Run Launch-Windows.cmd first.
  pause
  exit /b 1
)
echo Close any other camera apps. This local test reads 30 frames and saves only a diagnostic report.
".venv\Scripts\python.exe" camera_check.py --index 0
pause
