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

$PythonCommand = Get-Command py -ErrorAction SilentlyContinue
if ($PythonCommand) {
    $Python = "py"
    $PythonArgs = @("-3")
} else {
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $PythonCommand) { Stop-Install "Python 3.10–3.14 is required. Install Python and rerun." }
    $Python = $PythonCommand.Source
    $PythonArgs = @()
}

$Version = & $Python @PythonArgs -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($LASTEXITCODE -ne 0 -or $Version -notmatch "^3\.(10|11|12|13|14)$") {
    Stop-Install "Python 3.10–3.14 is required; found $Version."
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
