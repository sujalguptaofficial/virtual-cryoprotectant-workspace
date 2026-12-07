# One-line bootstrap installer for Virtual Cryoprotectant Workspace on Windows
# Usage (Command Prompt or PowerShell):
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace/main/install.ps1 | iex"
# Copyright 2026 Sujal Gupta. SPDX-License-Identifier: AGPL-3.0-only (see LICENSE).

& {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    if ($env:VCW_WELCOME_SHOWN -ne "1") {
        Write-Host ""
        Write-Host "=============================================================================="
        Write-Host "  ##### #   #   ###   #   # #   #   #   #  ###  #   #"
        Write-Host "    #   #   #  #   #  ##  # #  #     # #  #   # #   #"
        Write-Host "    #   #####  #####  # # # ###       #   #   # #   #"
        Write-Host "    #   #   #  #   #  #  ## #  #      #   #   # #   #"
        Write-Host "    #   #   #  #   #  #   # #   #     #    ###   ###"
        Write-Host ""
        Write-Host "  Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta"
        Write-Host "  https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace"
        Write-Host "=============================================================================="
        Write-Host ""
        Write-Host "Starting automatic download and system requirement check..."
        Write-Host ""
        $env:VCW_WELCOME_SHOWN = "1"
    }

    $RepoGitUrl = if ($env:VCW_REPO_GIT_URL) { $env:VCW_REPO_GIT_URL } else { "https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace.git" }
    $RepoZipUrl = if ($env:VCW_REPO_ZIP_URL) { $env:VCW_REPO_ZIP_URL } else { "https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace/archive/refs/heads/main.zip" }
    $CallerDir = (Get-Location).Path

    if ($env:VCW_INSTALL_DIR) {
        $TargetDir = $env:VCW_INSTALL_DIR
    } elseif ((Test-Path -LiteralPath ".\run_workspace.py") -and (Test-Path -LiteralPath ".\vcw\app.py")) {
        $TargetDir = $CallerDir
    } else {
        $TargetDir = Join-Path $CallerDir "virtual-cryoprotectant-workspace"
    }

    $VcwCloned = "0"
    $EntryScript = Join-Path $TargetDir "run_workspace.py"

    if (-not (Test-Path -LiteralPath $EntryScript)) {
        Write-Host "Downloading Virtual Cryoprotectant Workspace into $TargetDir..."
        if ((Test-Path -LiteralPath $TargetDir) -and ($TargetDir -ne $CallerDir) -and ($TargetDir -ne $HOME)) {
            Remove-Item -LiteralPath $TargetDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        $ClonedWithGit = $false
        if (Get-Command git -ErrorAction SilentlyContinue) {
            $PrevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Continue"
                & git clone $RepoGitUrl $TargetDir
                $GitCode = $LASTEXITCODE
            } catch {
                $GitCode = 1
            } finally {
                $ErrorActionPreference = $PrevEap
            }
            if (($GitCode -eq 0) -and (Test-Path -LiteralPath $EntryScript)) {
                $ClonedWithGit = $true
            }
        }
        if (-not $ClonedWithGit) {
            if ((Test-Path -LiteralPath $TargetDir) -and (-not (Test-Path -LiteralPath $EntryScript)) -and ($TargetDir -ne $CallerDir) -and ($TargetDir -ne $HOME)) {
                Remove-Item -LiteralPath $TargetDir -Recurse -Force -ErrorAction SilentlyContinue
            }
            $TmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("vcw_install_" + [System.Guid]::NewGuid().ToString("N"))
            New-Item -ItemType Directory -Force -Path $TmpRoot | Out-Null
            try {
                $ZipPath = Join-Path $TmpRoot "vcw.zip"
                $ExtractDir = Join-Path $TmpRoot "extracted"
                Invoke-WebRequest -UseBasicParsing -Uri $RepoZipUrl -OutFile $ZipPath
                Expand-Archive -LiteralPath $ZipPath -DestinationPath $ExtractDir -Force
                $Inner = Get-ChildItem -LiteralPath $ExtractDir -Directory | Select-Object -First 1
                if ((-not $Inner) -or (-not (Test-Path -LiteralPath (Join-Path $Inner.FullName "run_workspace.py")))) {
                    throw "Downloaded archive did not contain run_workspace.py."
                }
                $ParentDir = Split-Path -Parent $TargetDir
                if ($ParentDir -and (-not (Test-Path -LiteralPath $ParentDir))) {
                    New-Item -ItemType Directory -Force -Path $ParentDir | Out-Null
                }
                if (Test-Path -LiteralPath $TargetDir) {
                    Remove-Item -LiteralPath $TargetDir -Recurse -Force
                }
                Move-Item -LiteralPath $Inner.FullName -Destination $TargetDir
            } finally {
                if (Test-Path -LiteralPath $TmpRoot) {
                    Remove-Item -LiteralPath $TmpRoot -Recurse -Force -ErrorAction SilentlyContinue
                }
            }
        }
        $VcwCloned = "1"
    } else {
        Write-Host "[OK] Workspace directory found at $TargetDir"
    }

    Set-Location -LiteralPath $TargetDir
    $env:VCW_REPO_CLONED = $VcwCloned
    & ".\start_windows.bat" @args
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} @args
