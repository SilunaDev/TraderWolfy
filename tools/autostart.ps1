# Start the paper trader and dashboard at Windows sign-in (current user only, no administrator rights).
#   .\tools\autostart.ps1            install and start now
#   .\tools\autostart.ps1 -Remove    stop both and remove autostart
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$svc = Join-Path $root '.venv\service'
$pyHome = ((Get-Content (Join-Path $root '.venv\pyvenv.cfg')) -match '^home\s*=')[0] -replace '^home\s*=\s*', ''
$user = "$env:USERDOMAIN\$env:USERNAME"
$apps = [ordered]@{ 'TraderWolfy-Paper' = 'paper'; 'TraderWolfy-Dashboard' = 'dashboard' }
foreach ($name in $apps.Keys) {
    if ($Remove) {
        Stop-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
        Get-Process -Name $name -ErrorAction SilentlyContinue | Stop-Process -Force
        Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
        "Removed $name"; continue
    }
    # A named copy of the real windowless Python (not the venv redirector, which opens a console when renamed).
    # It finds ..\pyvenv.cfg, so it uses the project's packages, and shows as one process in Task Manager > Details.
    New-Item -ItemType Directory -Force $svc | Out-Null
    foreach ($dll in 'python312.dll', 'python3.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') { if (-not (Test-Path (Join-Path $svc $dll))) { Copy-Item (Join-Path $pyHome $dll) $svc } }
    $exe = Join-Path $svc "$name.exe"
    if (-not (Test-Path $exe)) { Copy-Item (Join-Path $pyHome 'pythonw.exe') $exe }
    $action = New-ScheduledTaskAction -Execute $exe -Argument "-W ignore -m astra_lab.service $($apps[$name])" -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'TraderWolfy research lab. Virtual funds only.' -Force | Out-Null
    Start-ScheduledTask -TaskName $name
    "Installed and started $name"
}
