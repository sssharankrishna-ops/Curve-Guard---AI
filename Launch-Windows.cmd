@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\curveguard.ready" (
  "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto fail
  "%PY%" -m pip install -r requirements.txt || goto fail
  "%PY%" -m pip check || goto fail
  "%PY%" fetch_model.py || goto fail
  "%PY%" -m pytest -q || goto fail
  echo ready > ".venv\curveguard.ready"
)
"%PY%" -m streamlit run app.py --server.address localhost
if errorlevel 1 goto fail
exit /b 0
:fail
echo Setup or launch failed. Check the error above and the Python 3.11 instructions in README.md.
pause
exit /b 1
