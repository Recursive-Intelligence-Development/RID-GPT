# Install RID-GPT into a dedicated per-user Python virtual environment.
$ErrorActionPreference = "Stop"

$PackageSpec = if ($env:RIDGPT_PACKAGE_SPEC) { $env:RIDGPT_PACKAGE_SPEC } else { "rid-gpt" }
$InstallRoot = Join-Path $env:LOCALAPPDATA "RID-GPT"
$Venv = Join-Path $InstallRoot "venv"
$Scripts = Join-Path $Venv "Scripts"

function Fail([string]$Message) {
    Write-Error "RID-GPT installer: $Message"
    exit 1
}

$Architecture = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($Architecture -notin @("X64", "Arm64")) {
    Fail "Unsupported CPU architecture: $Architecture (supported: X64 and Arm64)."
}

$Python = $null
$PythonArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($Version in @("3.14", "3.13", "3.12", "3.11", "3.10")) {
        try {
            & py "-$Version" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $Python = "py"
                $PythonArgs = @("-$Version")
                break
            }
        } catch { }
    }
}
if (-not $Python -and (Get-Command python -ErrorAction SilentlyContinue)) {
    try {
        & python -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { $Python = "python" }
    } catch { }
}
if (-not $Python) {
    Fail "Python 3.10–3.14 was not found. Install a supported Python version and retry."
}

Write-Host "Installing RID-GPT for Windows/$Architecture using $Python $($PythonArgs -join ' ')"
New-Item -ItemType Directory -Force -Path $InstallRoot | Out-Null
if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) {
    if (Test-Path $Venv) { Remove-Item -Recurse -Force $Venv }
    & $Python @PythonArgs -m venv $Venv
    if ($LASTEXITCODE -ne 0) { Fail "Could not create the virtual environment." }
}

$VenvPython = Join-Path $Scripts "python.exe"
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fail "Could not upgrade pip in the RID-GPT environment." }
& $VenvPython -m pip install --upgrade $PackageSpec
if ($LASTEXITCODE -ne 0) { Fail "Could not install $PackageSpec." }

foreach ($CommandName in @("RIDGPT", "ridgpt", "rid-gpt")) {
    if (-not (Test-Path (Join-Path $Scripts "$CommandName.exe"))) {
        Fail "The installed package did not provide $CommandName.exe."
    }
}

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @()
if ($UserPath) { $PathEntries = $UserPath -split ";" }
if ($Scripts -notin $PathEntries) {
    $NewPath = if ([string]::IsNullOrWhiteSpace($UserPath)) { $Scripts } else { "$UserPath;$Scripts" }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "Added RID-GPT to your user PATH. Restart your terminal to use it."
} else {
    Write-Host "RID-GPT is already on your user PATH."
}

Write-Host ""
Write-Host "RID-GPT installation completed."
Write-Host "Open a new terminal and run: RIDGPT"
