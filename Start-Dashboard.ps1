# Starts the Pick of the Day dashboard (if it is not already running) and opens it in the browser.
# Usage: right-click > Run with PowerShell, or use the desktop shortcut.
#   -Lan   also make it reachable from other devices on the same Wi-Fi / network
param([switch]$Lan, [int]$Port = 8501)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$url = "http://localhost:$Port"
$health = "http://127.0.0.1:$Port/_stcore/health"

# Pick up the Upstox token saved as a Windows user environment variable (never stored in this folder).
if (-not $env:UPSTOX_ACCESS_TOKEN) {
    $env:UPSTOX_ACCESS_TOKEN = [Environment]::GetEnvironmentVariable('UPSTOX_ACCESS_TOKEN', 'User')
}

function Test-Dashboard {
    try { return (Invoke-WebRequest $health -UseBasicParsing -TimeoutSec 2).Content -eq 'ok' }
    catch { return $false }
}

function Find-Python {
    foreach ($c in @("$here\.venv\Scripts\python.exe", 'py', 'python')) {
        if ($c -like '*.exe' -and -not (Test-Path $c)) { continue }
        try {
            & $c -c "import streamlit" 2>$null
            if ($LASTEXITCODE -eq 0) { return $c }
        } catch { }
    }
    return $null
}

if (-not (Test-Dashboard)) {
    $py = Find-Python
    if (-not $py) {
        Add-Type -AssemblyName PresentationFramework
        [System.Windows.MessageBox]::Show("Python with Streamlit was not found.`nRun run_dashboard.bat once to install everything.", 'Pick of the Day') | Out-Null
        exit 1
    }
    $addr = if ($Lan) { '0.0.0.0' } else { '127.0.0.1' }
    $stArgs = @('-m', 'streamlit', 'run', 'app.py', '--server.headless', 'true', '--server.port', "$Port",
              '--server.address', $addr)
    $log = Join-Path $env:TEMP 'pick_of_the_day_streamlit.log'
    Start-Process -FilePath $py -ArgumentList $stArgs -WorkingDirectory $here -WindowStyle Hidden `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    for ($i = 0; $i -lt 90 -and -not (Test-Dashboard); $i++) { Start-Sleep -Seconds 1 }
    if (-not (Test-Dashboard)) {
        Add-Type -AssemblyName PresentationFramework
        [System.Windows.MessageBox]::Show("The dashboard did not start. See $log.err", 'Pick of the Day') | Out-Null
        exit 1
    }
}

if ($Lan) {
    $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.PrefixOrigin -ne 'WellKnown' } |
        Select-Object -ExpandProperty IPAddress
    $msg = "Others on the same network can open:`n" + (($ips | ForEach-Object { "http://${_}:$Port" }) -join "`n") +
           "`n`nIf Windows asks, allow Python through the firewall on Private networks."
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show($msg, 'Pick of the Day - network sharing') | Out-Null
}

Start-Process $url


