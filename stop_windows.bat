@echo off
REM Turn off Virtual Cryoprotectant Workspace on Windows (127.0.0.1:8765)
REM Copyright 2026 Sujal Gupta. SPDX-License-Identifier: AGPL-3.0-only (see LICENSE).

cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_workspace.py --stop %*
    exit /b %ERRORLEVEL%
)

where uv >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    uv run vcw --stop %*
    exit /b %ERRORLEVEL%
)

where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    py -3 run_workspace.py --stop %*
    exit /b %ERRORLEVEL%
)

python run_workspace.py --stop %*
exit /b %ERRORLEVEL%
