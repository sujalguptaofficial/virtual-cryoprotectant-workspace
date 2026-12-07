@echo off
REM Launch Virtual Cryoprotectant Workspace on Windows (127.0.0.1:8765)
REM Copyright 2026 Sujal Gupta. SPDX-License-Identifier: AGPL-3.0-only (see LICENSE).

setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    where uv >nul 2>nul
    if %ERRORLEVEL% EQU 0 (
        echo Setting up local Python virtual environment ^(.venv^) with uv...
        uv sync --inexact
    ) else (
        echo Error: .venv\Scripts\python.exe was not found and uv is not installed.
        echo Install uv or create .venv with Python 3.11+ before running this launcher.
        pause
        exit /b 1
    )
)

set "USER_VT_INDEX=%USERPROFILE%\.vcw_local\COSMOSAC\profiles\VT2005\Sigma_Profile_Database_Index_v2.txt"
set "SIBLING_VT_INDEX=%~dp0..\COSMOSAC\profiles\VT2005\Sigma_Profile_Database_Index_v2.txt"
if "%VCW_VT2005_DIR%"=="" (
    if not exist "%USER_VT_INDEX%" (
        if not exist "%SIBLING_VT_INDEX%" (
            where git >nul 2>nul
            if %ERRORLEVEL% EQU 0 (
                echo Fetching NIST VT-2005 sigma profiles into %%USERPROFILE%%\.vcw_local\COSMOSAC...
                if exist "%USERPROFILE%\.vcw_local\COSMOSAC" rmdir /s /q "%USERPROFILE%\.vcw_local\COSMOSAC"
                git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/COSMOSAC.git "%USERPROFILE%\.vcw_local\COSMOSAC" >nul 2>nul
                if exist "%USERPROFILE%\.vcw_local\COSMOSAC\.git" (
                    git -C "%USERPROFILE%\.vcw_local\COSMOSAC" sparse-checkout set profiles/VT2005 profiles/UD >nul 2>nul
                )
            )
        )
    )
)

".venv\Scripts\python.exe" run_workspace.py --host 127.0.0.1 --port 8765 %*
endlocal
