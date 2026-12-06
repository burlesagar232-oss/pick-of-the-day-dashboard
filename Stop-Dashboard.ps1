# Stops the Pick of the Day dashboard (the Streamlit process listening on the port).
param([int]$Port = 8501)
$pids = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique
foreach ($p in $pids) {
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$p" -ErrorAction SilentlyContinue
    if ($proc -and $proc.CommandLine -match 'streamlit') { Stop-Process -Id $p -Force }
}
Add-Type -AssemblyName PresentationFramework
$text = if ($pids) { 'Dashboard stopped.' } else { 'Dashboard was not running.' }
[System.Windows.MessageBox]::Show($text, 'Pick of the Day') | Out-Null
