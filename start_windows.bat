@echo off
REM Launch Virtual Cryoprotectant Workspace on Windows (127.0.0.1:8765)
REM Copyright 2026 Sujal Gupta. SPDX-License-Identifier: AGPL-3.0-only (see LICENSE).

cd /d "%~dp0"
set "VCW_SCRIPT_ROOT=%CD%"
setlocal EnableDelayedExpansion

set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

set "_VCW_WS=%VCW_WELCOME_SHOWN%"
if defined _VCW_WS set "_VCW_WS=!_VCW_WS: =!"
if not "!_VCW_WS!"=="1" (
    echo.
    echo ==============================================================================
    echo   ##### #   #   ###   #   # #   #   #   #  ###  #   #
    echo     #   #   #  #   #  ##  # #  #     # #  #   # #   #
    echo     #   #####  #####  # # # ###       #   #   # #   #
    echo     #   #   #  #   #  #  ## #  #      #   #   # #   #
    echo     #   #   #  #   #  #   # #   #     #    ###   ###
    echo.
    echo   Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta
    echo   https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace
    echo ==============================================================================
    echo.
    set "VCW_WELCOME_SHOWN=1"
)

set "AUTO_DOWNLOADED="
set "_VCW_RC=%VCW_REPO_CLONED%"
if defined _VCW_RC set "_VCW_RC=!_VCW_RC: =!"
if "!_VCW_RC!"=="1" (
    call :record_dl "Virtual Cryoprotectant Workspace repository and reference datasets"
)

echo [1/6] Checking Python 3.11+ virtual environment and uv package manager...
if not exist ".venv\Scripts\python.exe" (
    where uv >nul 2>nul
    if !ERRORLEVEL! NEQ 0 (
        echo       uv not found; downloading uv automatically...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "try { irm https://astral.sh/uv/install.ps1 | iex } catch { exit 1 }" >nul 2>nul
        set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
        where uv >nul 2>nul
        if !ERRORLEVEL! NEQ 0 (
            where winget >nul 2>nul
            if !ERRORLEVEL! EQU 0 (
                winget install --id=Astral-sh.uv -e --accept-package-agreements --accept-source-agreements >nul 2>nul
                set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
            )
        )
        where uv >nul 2>nul
        if !ERRORLEVEL! EQU 0 (
            call :record_dl "uv Python package manager"
        )
    )

    where uv >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        echo       Creating local Python 3.11+ virtual environment ^(.venv^) with uv...
        uv sync --inexact
        if exist ".venv\Scripts\python.exe" (
            call :record_dl "Python 3.11+ virtual environment (.venv) and core scientific packages"
        )
    ) else (
        set "PY_CMD="
        py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
        if !ERRORLEVEL! EQU 0 set "PY_CMD=py -3.12"
        if "!PY_CMD!"=="" (
            py -3.11 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
            if !ERRORLEVEL! EQU 0 set "PY_CMD=py -3.11"
        )
        if "!PY_CMD!"=="" (
            py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
            if !ERRORLEVEL! EQU 0 set "PY_CMD=py -3"
        )
        if "!PY_CMD!"=="" (
            python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
            if !ERRORLEVEL! EQU 0 set "PY_CMD=python"
        )
        if not "!PY_CMD!"=="" (
            echo       Creating local Python 3.11+ virtual environment ^(.venv^) with !PY_CMD!...
            !PY_CMD! -m venv .venv
            if exist ".venv\Scripts\python.exe" (
                ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul
                ".venv\Scripts\pip.exe" install .
                if !ERRORLEVEL! EQU 0 (
                    call :record_dl "Python 3.11+ virtual environment (.venv) and core scientific packages"
                )
            )
        )
    )
    if not exist ".venv\Scripts\python.exe" (
        echo Error: Could not find or install uv or Python 3.11+.
        echo Install uv ^(https://docs.astral.sh/uv/^) or Python 3.11+ and run start_windows.bat again.
        exit /b 1
    )
) else (
    echo       [OK] Local virtual environment ^(.venv^) found.
)

echo [2/6] Checking core scientific engines ^(RDKit, LightGBM, scikit-learn, SciPy, NumPy, pandas^)...
".venv\Scripts\python.exe" -c "import fastapi, uvicorn, pydantic, numpy, scipy, pandas, sklearn, rdkit, lightgbm" >nul 2>nul
if !ERRORLEVEL! NEQ 0 (
    echo       Missing scientific Python package^(s^) detected; installing automatically...
    where uv >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        uv sync --inexact
    ) else (
        ".venv\Scripts\pip.exe" install .
    )
    ".venv\Scripts\python.exe" -c "import fastapi, uvicorn, pydantic, numpy, scipy, pandas, sklearn, rdkit, lightgbm" >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        call :record_dl "Core scientific Python packages (RDKit, LightGBM, scikit-learn, SciPy, NumPy, pandas)"
    ) else (
        echo Error: Core scientific Python packages could not be installed. Check your internet connection.
        exit /b 1
    )
) else (
    echo       [OK] RDKit, LightGBM, scikit-learn, SciPy, NumPy, and pandas verified.
)

echo [3/6] Checking openCOSMO-RS continuum solvation solver ^(opencosmorspy^)...
".venv\Scripts\python.exe" -c "import opencosmorspy" >nul 2>nul
if !ERRORLEVEL! NEQ 0 (
    echo       openCOSMO-RS solver is missing; downloading opencosmorspy automatically...
    where uv >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        uv sync --extra cosmors --inexact
    ) else (
        ".venv\Scripts\pip.exe" install "opencosmorspy>=1.0.0"
    )
    ".venv\Scripts\python.exe" -c "import opencosmorspy" >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        call :record_dl "openCOSMO-RS continuum solvation solver (opencosmorspy)"
        echo       [OK] openCOSMO-RS solver installed.
    ) else (
        echo       [NOTE] openCOSMO-RS package could not be downloaded right now ^(Stage 2 COSMO-SAC and ORCA .inp export remain ready^).
    )
) else (
    echo       [OK] openCOSMO-RS solver ^(opencosmorspy^) verified.
)

echo [4/6] Checking COSMO-SAC quantum sigma profiles ^(NIST VT-2005 and UD-2017^)...
set "USER_VT_INDEX=%USERPROFILE%\.vcw_local\COSMOSAC\profiles\VT2005\Sigma_Profile_Database_Index_v2.txt"
set "SIBLING_VT_INDEX=!VCW_SCRIPT_ROOT!\..\COSMOSAC\profiles\VT2005\Sigma_Profile_Database_Index_v2.txt"
set "VT_PRESENT=0"
if not "%VCW_VT2005_DIR%"=="" (
    if exist "%VCW_VT2005_DIR%\Sigma_Profile_Database_Index_v2.txt" set "VT_PRESENT=1"
) else (
    if exist "%USER_VT_INDEX%" set "VT_PRESENT=1"
    if exist "!SIBLING_VT_INDEX!" set "VT_PRESENT=1"
)
if "!VT_PRESENT!"=="1" (
    echo       [OK] COSMO-SAC sigma profiles verified.
) else (
    if not "%VCW_DISABLE_VT2005_AUTODETECT%"=="1" if "%VCW_VT2005_DIR%"=="" (
        echo       COSMO-SAC profiles missing; downloading NIST VT-2005 and UD-2017...
        if not exist "%USERPROFILE%\.vcw_local" mkdir "%USERPROFILE%\.vcw_local"
        if exist "%USERPROFILE%\.vcw_local\COSMOSAC" rmdir /s /q "%USERPROFILE%\.vcw_local\COSMOSAC"
        where git >nul 2>nul
        if !ERRORLEVEL! EQU 0 (
            git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/COSMOSAC.git "%USERPROFILE%\.vcw_local\COSMOSAC" >nul 2>nul
            if exist "%USERPROFILE%\.vcw_local\COSMOSAC\.git" (
                git -C "%USERPROFILE%\.vcw_local\COSMOSAC" sparse-checkout set profiles/VT2005 profiles/UD >nul 2>nul
            )
        )
        if not exist "%USER_VT_INDEX%" (
            powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12; $t=Join-Path ([IO.Path]::GetTempPath()) ('vcw_vt_' + [Guid]::NewGuid().ToString('N')); New-Item -ItemType Directory -Force $t | Out-Null; try { $z=Join-Path $t 'vt.zip'; $x=Join-Path $t 'ex'; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/usnistgov/COSMOSAC/archive/refs/heads/master.zip' -OutFile $z; Expand-Archive -LiteralPath $z -DestinationPath $x -Force; $in=Get-ChildItem -LiteralPath $x -Directory | Select-Object -First 1; $d=Join-Path $env:USERPROFILE '.vcw_local\COSMOSAC\profiles'; if (Test-Path -LiteralPath (Join-Path $env:USERPROFILE '.vcw_local\COSMOSAC')) { Remove-Item -LiteralPath (Join-Path $env:USERPROFILE '.vcw_local\COSMOSAC') -Recurse -Force }; New-Item -ItemType Directory -Force $d | Out-Null; foreach ($s in @('VT2005','UD')) { $p=Join-Path $in.FullName ('profiles\' + $s); if (Test-Path -LiteralPath $p) { Move-Item -LiteralPath $p -Destination (Join-Path $d $s) } } } finally { Remove-Item -LiteralPath $t -Recurse -Force -ErrorAction SilentlyContinue }" >nul 2>nul
        )
        if exist "%USER_VT_INDEX%" (
            call :record_dl "NIST VT-2005 and UD-2017 COSMO-SAC sigma profiles"
            echo       [OK] COSMO-SAC sigma profiles downloaded.
            set "VT_PRESENT=1"
        )
    )
    if not "!VT_PRESENT!"=="1" (
        echo       [NOTE] COSMO-SAC sigma profiles not yet downloaded ^(install anytime via System check^).
    )
)

echo [5/6] Checking ORCA .orcacosmo solvation reference profiles...
set "USER_ORCA_WATER=%USERPROFILE%\.vcw_local\openCOSMO-RS_py\tests\COSMO_ORCA\water.orcacosmo"
set "SIBLING_ORCA_WATER=!VCW_SCRIPT_ROOT!\..\openCOSMO-RS_py\tests\COSMO_ORCA\water.orcacosmo"
set "ORCA_PRESENT=0"
if not "%VCW_ORCACOSMO_DIR%"=="" (
    if exist "%VCW_ORCACOSMO_DIR%\water.orcacosmo" set "ORCA_PRESENT=1"
) else (
    if exist "%USER_ORCA_WATER%" set "ORCA_PRESENT=1"
    if exist "!SIBLING_ORCA_WATER!" set "ORCA_PRESENT=1"
)
if "!ORCA_PRESENT!"=="1" (
    echo       [OK] ORCA .orcacosmo solvation profiles verified.
) else (
    if not "%VCW_DISABLE_ORCA_AUTODETECT%"=="1" if "%VCW_ORCACOSMO_DIR%"=="" (
        echo       ORCA .orcacosmo profiles missing; downloading TU Hamburg reference profiles...
        if not exist "%USERPROFILE%\.vcw_local" mkdir "%USERPROFILE%\.vcw_local"
        if exist "%USERPROFILE%\.vcw_local\openCOSMO-RS_py" rmdir /s /q "%USERPROFILE%\.vcw_local\openCOSMO-RS_py"
        where git >nul 2>nul
        if !ERRORLEVEL! EQU 0 (
            git clone --depth 1 --filter=blob:none --sparse https://github.com/TUHH-TVT/openCOSMO-RS_py.git "%USERPROFILE%\.vcw_local\openCOSMO-RS_py" >nul 2>nul
            if exist "%USERPROFILE%\.vcw_local\openCOSMO-RS_py\.git" (
                git -C "%USERPROFILE%\.vcw_local\openCOSMO-RS_py" sparse-checkout set tests/COSMO_ORCA >nul 2>nul
            )
        )
        if not exist "%USER_ORCA_WATER%" (
            powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12; $t=Join-Path ([IO.Path]::GetTempPath()) ('vcw_orca_' + [Guid]::NewGuid().ToString('N')); New-Item -ItemType Directory -Force $t | Out-Null; try { $z=Join-Path $t 'orca.zip'; $x=Join-Path $t 'ex'; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/TUHH-TVT/openCOSMO-RS_py/archive/refs/heads/master.zip' -OutFile $z; Expand-Archive -LiteralPath $z -DestinationPath $x -Force; $in=Get-ChildItem -LiteralPath $x -Directory | Select-Object -First 1; $d=Join-Path $env:USERPROFILE '.vcw_local\openCOSMO-RS_py\tests'; if (Test-Path -LiteralPath (Join-Path $env:USERPROFILE '.vcw_local\openCOSMO-RS_py')) { Remove-Item -LiteralPath (Join-Path $env:USERPROFILE '.vcw_local\openCOSMO-RS_py') -Recurse -Force }; New-Item -ItemType Directory -Force $d | Out-Null; $p=Join-Path $in.FullName 'tests\COSMO_ORCA'; if (Test-Path -LiteralPath $p) { Move-Item -LiteralPath $p -Destination (Join-Path $d 'COSMO_ORCA') } } finally { Remove-Item -LiteralPath $t -Recurse -Force -ErrorAction SilentlyContinue }" >nul 2>nul
        )
        if exist "%USER_ORCA_WATER%" (
            call :record_dl "TU Hamburg ORCA .orcacosmo solvation reference profiles"
            echo       [OK] ORCA .orcacosmo solvation profiles downloaded.
            set "ORCA_PRESENT=1"
        )
    )
    if not "!ORCA_PRESENT!"=="1" (
        echo       [NOTE] ORCA .orcacosmo profiles not yet downloaded ^(install anytime via System check^).
    )
)

echo [6/6] Checking GROMACS ^(gmx^) molecular dynamics engine...
".venv\Scripts\python.exe" -c "from vcw.app import _find_gmx_executable; raise SystemExit(0 if _find_gmx_executable() else 1)" >nul 2>nul
if !ERRORLEVEL! NEQ 0 (
    if not "%VCW_SKIP_SYSTEM_BINARY_INSTALL%"=="1" (
        where winget >nul 2>nul
        if !ERRORLEVEL! EQU 0 (
            echo       GROMACS ^(gmx^) is missing; attempting automatic installation via winget...
            winget install --id GROMACS.GROMACS -e --accept-package-agreements --accept-source-agreements >nul 2>nul
        )
    )
    ".venv\Scripts\python.exe" -c "from vcw.app import _find_gmx_executable; raise SystemExit(0 if _find_gmx_executable() else 1)" >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        call :record_dl "GROMACS molecular dynamics binary (gmx)"
        echo       [OK] GROMACS ^(gmx^) installed.
    ) else (
        echo       [NOTE] GROMACS binary not on PATH; Stage 3 3D conformers and rheology remain ready ^(install GROMACS anytime via System check^).
    )
) else (
    echo       [OK] GROMACS ^(gmx^) molecular dynamics engine verified.
)

set "VCW_AUTO_DOWNLOADED=!AUTO_DOWNLOADED!"
set "VCW_SKIP_AUTO_SETUP=1"
".venv\Scripts\python.exe" run_workspace.py --host 127.0.0.1 --port 8765 %*
endlocal
exit /b %ERRORLEVEL%

:record_dl
if "!AUTO_DOWNLOADED!"=="" (
    set "AUTO_DOWNLOADED=%~1"
) else (
    set "AUTO_DOWNLOADED=!AUTO_DOWNLOADED!;%~1"
)
exit /b 0
