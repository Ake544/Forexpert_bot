<#
    Register (or replace) the "Forexpert" scheduled task.

    The task runs at logon as the current user, keeps only one instance alive
    (IgnoreNew), restarts up to 3 times after a crash, and has no time limit so
    the live loop can run indefinitely. No admin rights are required for a
    per-user logon task.

    Run:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_task.ps1
#>
[CmdletBinding()]
param(
    [string]$TaskName = "Forexpert",
    [string]$RepoRoot,
    [string]$Mt5Path = "C:\Program Files\MetaTrader 5\terminal64.exe"
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = Join-Path (Split-Path -Parent $PSCommandPath) ".."
}
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
$launcher = Join-Path $RepoRoot "scripts\run_forexpert.ps1"
if (-not (Test-Path -LiteralPath $launcher)) {
    throw "launcher not found: $launcher"
}

$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument (
    "-NoProfile -ExecutionPolicy Bypass -File `"$launcher`" " +
    "-RepoRoot `"$RepoRoot`" -Mt5Path `"$Mt5Path`""
)
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet `
    -MultipleInstances IgnoreNew `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Settings $settings -Description "Forexpert live signal loop (alerts only)" -Force | Out-Null

Write-Host "registered scheduled task '$TaskName' -> $launcher"
