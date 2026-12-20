<#
    Forexpert live-loop launcher.

    - ensures the MetaTrader 5 terminal is running (starts it when needed, since
      the MT5 candle source talks to a live terminal)
    - runs `python -m forexpert run` from the repository root
    - appends console output to logs\console.log; the app itself writes the
      rotating log to logs\forexpert.log (runtime.log_file)

    Invoked by the "Forexpert" scheduled task (see install_task.ps1), but it can
    also be run by hand.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot,
    [string]$Mt5Path = "C:\Program Files\MetaTrader 5\terminal64.exe",
    [int]$Mt5WaitSeconds = 60
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = Join-Path (Split-Path -Parent $PSCommandPath) ".."
}
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
Set-Location -LiteralPath $RepoRoot

$logDir = Join-Path $RepoRoot "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$consoleLog = Join-Path $logDir "console.log"

function Write-Log([string]$Message) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $line | Tee-Object -FilePath $consoleLog -Append
}

# 1) the MT5 source needs the terminal to be running.
if (-not (Get-Process -Name terminal64 -ErrorAction SilentlyContinue)) {
    if (Test-Path -LiteralPath $Mt5Path) {
        Write-Log "starting MetaTrader 5: $Mt5Path"
        Start-Process -FilePath $Mt5Path | Out-Null
        $deadline = (Get-Date).AddSeconds($Mt5WaitSeconds)
        while (-not (Get-Process -Name terminal64 -ErrorAction SilentlyContinue) -and (Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 2
        }
    }
    if (-not (Get-Process -Name terminal64 -ErrorAction SilentlyContinue)) {
        Write-Log "WARNING: MetaTrader 5 is not running; FX fetches will fail until it is"
    }
}

# 2) run the loop. The single-instance lock inside `forexpert run` stops a second
#    copy from driving the same state.
Write-Log "starting: python -m forexpert run"
# The Python logger writes to stderr; with ErrorActionPreference=Stop PowerShell
# would turn the first log line into a terminating NativeCommandError and kill the
# loop. Keep going and read the real exit code instead.
$previous = $ErrorActionPreference
$ErrorActionPreference = "Continue"
python -m forexpert run *>> $consoleLog
$code = $LASTEXITCODE
$ErrorActionPreference = $previous
Write-Log "forexpert run exited with code $code"
exit $code
