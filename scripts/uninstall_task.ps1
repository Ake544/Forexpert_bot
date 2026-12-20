<#
    Remove the "Forexpert" scheduled task (does not touch data/ or config/).
    Run:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\uninstall_task.ps1
#>
[CmdletBinding()]
param([string]$TaskName = "Forexpert")

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -eq $existing) {
    Write-Host "no scheduled task named '$TaskName'"
    exit 0
}
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
Write-Host "removed scheduled task '$TaskName'"
