@echo off
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Training environment missing. Run setup-env.ps1 first.
  exit /b 2
)
"%~dp0.venv\Scripts\python.exe" "%~dp0train.py" %*
exit /b %errorlevel%
