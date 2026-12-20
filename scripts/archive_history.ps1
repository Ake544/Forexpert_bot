<#
    Snapshot every enabled symbol's full provider history to data\csv.

    The CSV layout is exactly what CsvSource reads, so a broker-side history
    trim cannot lose candles permanently: point a symbol's provider at `csv`
    and it replays the archive.

    Run from Task Scheduler (e.g. daily) or by hand:
      powershell -NoProfile -ExecutionPolicy Bypass -File scripts\archive_history.ps1
#>
[CmdletBinding()]
param(
    [string]$RepoRoot,
    [int]$Bars = 200000
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = Join-Path (Split-Path -Parent $PSCommandPath) ".."
}
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
Set-Location -LiteralPath $RepoRoot

$logDir = Join-Path $RepoRoot "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "archive.log"

"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') starting archive" | Tee-Object -FilePath $log -Append
$previous = $ErrorActionPreference
$ErrorActionPreference = "Continue"
python -m forexpert archive --bars $Bars *>> $log
$code = $LASTEXITCODE
$ErrorActionPreference = $previous
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') archive exited with code $code" | Tee-Object -FilePath $log -Append
exit $code