$ErrorActionPreference = "Stop"

$Repo = "Recursive-Intelligence-Development/RID-GPT"
$Asset = "rid_gpt-0.1.0.tar.gz"
$InstallRoot = Join-Path $env:LOCALAPPDATA "RID-GPT"
$Venv = Join-Path $InstallRoot "venv"
$BinDir = Join-Path $InstallRoot "bin"
$Archive = Join-Path $env:TEMP $Asset

function Stop-Install([string]$Message) {
    Write-Error "RID-GPT installer: $Message"
    exit 1
}

# Prefer the interpreter selected on PATH (e.g. by the official Python
# installer or setup-python). The Windows "py -3" launcher may select a
# newer unsupported interpreter even when a supported one is on PATH.
$Python = $null
$PythonArgs = @()
$PythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($PythonCommand) {
    $Candidate = $PythonCommand.Source
    $CandidateVersion = & $Candidate -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    if ($LASTEXITCODE -eq 0 -and $CandidateVersion -match "^3\.(10|11|12|13|14)$") {
        $Python = $Candidate
    }
}

if (-not $Python) {
    $Launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($Launcher) {
        foreach ($Minor in @(14, 13, 12, 11, 10)) {
            & py "-3.$Minor" -c "import sys" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $Python = "py"
                $PythonArgs = @("-3.$Minor")
                break
            }
        }
    }
}
if (-not $Python) {
    Stop-Install "Python 3.10–3.14 is required. Install a supported Python version and rerun."
}

$ReleaseBase = if ($env:RID_GPT_RELEASE_BASE_URL) {
    $env:RID_GPT_RELEASE_BASE_URL.TrimEnd("/")
} else {
    "https://github.com/$Repo/releases/latest/download"
}
$Url = "$ReleaseBase/$Asset"
try {
    Invoke-WebRequest -Uri $Url -OutFile $Archive
} catch {
    Stop-Install "Could not download $Asset. Confirm that the latest GitHub Release includes this asset. $($_.Exception.Message)"
}
$ChecksumFile = Join-Path $env:TEMP "RID-GPT-SHA256SUMS"
try {
    Invoke-WebRequest -Uri "$ReleaseBase/SHA256SUMS" -OutFile $ChecksumFile
} catch {
    Stop-Install "Could not download release checksums. $($_.Exception.Message)"
}
$ChecksumLine = Get-Content $ChecksumFile | Where-Object { $_ -match '^\s*[0-9a-fA-F]{64}\s+\*?rid_gpt-0\.1\.0\.tar\.gz
New-Item -ItemType Directory -Force -Path $InstallRoot, $BinDir | Out-Null
& $Python @PythonArgs -m venv $Venv
if ($LASTEXITCODE -ne 0) { Stop-Install "Could not create the virtual environment." }
$VenvPython = Join-Path $Venv "Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Stop-Install "Could not upgrade pip." }
& $VenvPython -m pip install $Archive
if ($LASTEXITCODE -ne 0) { Stop-Install "Package installation failed." }

$Shim = Join-Path $BinDir "RIDGPT.cmd"
@"
@echo off
"$Venv\Scripts\rid-gpt-chat.exe" %*
"@ | Set-Content -Encoding ASCII $Shim

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @($UserPath -split ";" | Where-Object { $_ })
if ($PathEntries -notcontains $BinDir) {
    $NewPath = (@($PathEntries) + $BinDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
}
$env:Path = "$BinDir;$env:Path"
Remove-Item $Archive -Force -ErrorAction SilentlyContinue
Write-Host "RID-GPT installed. Start it with: RIDGPT"
Write-Host "Open a new terminal if RIDGPT is not found."
 } | Select-Object -First 1
if (-not $ChecksumLine -or $ChecksumLine -notmatch '^\s*([0-9a-fA-F]{64})\s+\*?rid_gpt-0\.1\.0\.tar\.gz
New-Item -ItemType Directory -Force -Path $InstallRoot, $BinDir | Out-Null
& $Python @PythonArgs -m venv $Venv
if ($LASTEXITCODE -ne 0) { Stop-Install "Could not create the virtual environment." }
$VenvPython = Join-Path $Venv "Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Stop-Install "Could not upgrade pip." }
& $VenvPython -m pip install $Archive
if ($LASTEXITCODE -ne 0) { Stop-Install "Package installation failed." }

$Shim = Join-Path $BinDir "RIDGPT.cmd"
@"
@echo off
"$Venv\Scripts\rid-gpt-chat.exe" %*
"@ | Set-Content -Encoding ASCII $Shim

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @($UserPath -split ";" | Where-Object { $_ })
if ($PathEntries -notcontains $BinDir) {
    $NewPath = (@($PathEntries) + $BinDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
}
$env:Path = "$BinDir;$env:Path"
Remove-Item $Archive -Force -ErrorAction SilentlyContinue
Write-Host "RID-GPT installed. Start it with: RIDGPT"
Write-Host "Open a new terminal if RIDGPT is not found."
) {
    Stop-Install "Release checksum for $Asset is missing or malformed."
}
$ExpectedHash = $Matches[1].ToLowerInvariant()
$ActualHash = (Get-FileHash -Path $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($ActualHash -ne $ExpectedHash) {
    Stop-Install "SHA-256 verification failed for $Asset."
}
Remove-Item $ChecksumFile -Force -ErrorAction SilentlyContinue

New-Item -ItemType Directory -Force -Path $InstallRoot, $BinDir | Out-Null
& $Python @PythonArgs -m venv $Venv
if ($LASTEXITCODE -ne 0) { Stop-Install "Could not create the virtual environment." }
$VenvPython = Join-Path $Venv "Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Stop-Install "Could not upgrade pip." }
& $VenvPython -m pip install $Archive
if ($LASTEXITCODE -ne 0) { Stop-Install "Package installation failed." }

$Shim = Join-Path $BinDir "RIDGPT.cmd"
@"
@echo off
"$Venv\Scripts\rid-gpt-chat.exe" %*
"@ | Set-Content -Encoding ASCII $Shim

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @($UserPath -split ";" | Where-Object { $_ })
if ($PathEntries -notcontains $BinDir) {
    $NewPath = (@($PathEntries) + $BinDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
}
$env:Path = "$BinDir;$env:Path"
Remove-Item $Archive -Force -ErrorAction SilentlyContinue
Write-Host "RID-GPT installed. Start it with: RIDGPT"
Write-Host "Open a new terminal if RIDGPT is not found."
