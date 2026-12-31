@echo off
REM Privacy-First 1-command local launcher (Windows).
REM Runs completely offline on 127.0.0.1 so research images never leave this machine.
cd /d "%~dp0"
if not exist ".venv" (
  python -m venv .venv
  .venv\Scripts\pip install --quiet pillow fastapi uvicorn python-multipart
)
if "%STUDIO_MODE%"=="" set STUDIO_MODE=local
echo Starting Synthetic Image Studio in %STUDIO_MODE% mode at http://127.0.0.1:8000
.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
