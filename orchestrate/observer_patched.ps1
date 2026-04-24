###############################################################################
# orchestrate_observer.ps1 — POC with dict-workers fix
# Patched from D:/Home/psmux/scripts/orchestrate_observer.ps1
#
# Bug in original: assumed state.json `workers` was an array with `.id`
# fields. Actual format is a dict keyed by worker id. Fix iterates properties.
###############################################################################

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$PlanDir,

    [string]$Session,

    [int]$PollMs = 2000,

    [int]$TailLines = 10,

    [switch]$VerboseOutput
)

$ErrorActionPreference = 'Stop'

$orchestrationRoot = Join-Path $PlanDir '.orchestration'
if (-not (Test-Path $orchestrationRoot)) {
    Write-Host "Waiting for $orchestrationRoot to exist..." -ForegroundColor Yellow
    while (-not (Test-Path $orchestrationRoot)) { Start-Sleep -Milliseconds 500 }
}

if (-not $Session) {
    $sessions = Get-ChildItem $orchestrationRoot -Directory | Sort-Object LastWriteTime -Descending
    if ($sessions.Count -eq 0) {
        Write-Host "Waiting for a session subdirectory under $orchestrationRoot..." -ForegroundColor Yellow
        while ((Get-ChildItem $orchestrationRoot -Directory).Count -eq 0) { Start-Sleep -Milliseconds 500 }
        $sessions = Get-ChildItem $orchestrationRoot -Directory | Sort-Object LastWriteTime -Descending
    }
    $Session = $sessions[0].Name
}

$statePath = Join-Path $orchestrationRoot "$Session/state.json"
Write-Host "Observing: $statePath" -ForegroundColor Cyan
Write-Host "Publish prefix: psmux/orchestrate/$Session/" -ForegroundColor Cyan

$milestones = @(
    @{ Kind = 'tests_passed';    Regex = '^\s*(\d+\s+passed)' }
    @{ Kind = 'tests_failed';    Regex = '^\s*(\d+\s+failed)' }
    @{ Kind = 'commit';          Regex = '^(\[[a-z0-9/_.-]+\s[0-9a-f]{7,}\].*)' }
    @{ Kind = 'task_complete';   Regex = '(?i)\b(TASK_COMPLETE)\b' }
    @{ Kind = 'task_blocked';    Regex = '(?i)\b(TASK_BLOCKED)\b' }
    @{ Kind = 'agent_milestone'; Regex = '^\[MILESTONE\]\s+(.+)$' }
)

function Publish-Mycel($topic, $payloadObj) {
    $json = $payloadObj | ConvertTo-Json -Compress -Depth 5
    & mycel pub $topic $json 2>&1 | Out-Null
    if ($VerboseOutput) {
        Write-Host "  pub $topic $json" -ForegroundColor DarkGray
    }
}

function Scan-Milestones($id, $newLines) {
    foreach ($line in $newLines) {
        foreach ($m in $milestones) {
            $mt = [regex]::Match($line, $m.Regex)
            if ($mt.Success) {
                Publish-Mycel "psmux/orchestrate/$Session/worker/$id/milestone" @{
                    kind  = $m.Kind
                    line  = $line.Trim()
                    match = $mt.Groups[1].Value
                }
            }
        }
    }
}

$lastStatus   = @{}
$lastCapture  = @{}
$terminal     = @{ 'Succeeded' = $true; 'Failed' = $true; 'Skipped' = $true }
# PowerShell hashtables are case-insensitive by default, so this matches
# lowercase status strings from state.json too.
$startTime    = Get-Date

while ($true) {
    if (-not (Test-Path $statePath)) {
        Start-Sleep -Milliseconds $PollMs
        continue
    }

    try {
        $state = Get-Content $statePath -Raw -ErrorAction Stop | ConvertFrom-Json
    } catch {
        Start-Sleep -Milliseconds 200
        continue
    }

    $allTerminal = $true
    $workerCount = 0
    $failedCount = 0
    $skippedCount = 0

    # FIX: state.json workers is a dict keyed by id, not an array.
    foreach ($prop in $state.workers.PSObject.Properties) {
        $id     = $prop.Name
        $worker = $prop.Value
        $status = $worker.status
        $paneId = $worker.pane_id
        $workerCount++

        if ($status -match '^(?i)failed$')  { $failedCount++  }
        if ($status -match '^(?i)skipped$') { $skippedCount++ }

        if ($lastStatus[$id] -ne $status) {
            Publish-Mycel "psmux/orchestrate/$Session/worker/$id/state" @{
                status       = $status
                exit_code    = $worker.exit_code
                pane_id      = $paneId
                crash_dump   = $worker.crash_dump_path
                elapsed_secs = [int]((Get-Date) - $startTime).TotalSeconds
            }
            $prev = if ($lastStatus[$id]) { $lastStatus[$id] } else { 'new' }
            $color = 'Yellow'
            if ($status -match '^(?i)failed$')    { $color = 'Red' }
            if ($status -match '^(?i)succeeded$') { $color = 'Green' }
            Write-Host ("[{0,-24}] {1,-14} -> {2}" -f $id, $prev, $status) -ForegroundColor $color
            $lastStatus[$id] = $status
        }

        if (-not $terminal[$status]) { $allTerminal = $false }

        if ($paneId -and ($status -match '^(?i)(running|pending)$')) {
            $now = & psmux capture-pane -t $paneId -p -S -5000 -J 2>$null
            if ($now) {
                $nowLines  = @($now -split "`r?`n")
                $prevLines = $lastCapture[$paneId]
                if ($prevLines) {
                    $prevLen = $prevLines.Count
                    if ($nowLines.Count -gt $prevLen) {
                        $delta = $nowLines[$prevLen..($nowLines.Count - 1)] | Where-Object { $_ -and $_.Trim() }
                        if ($delta.Count -gt 0) {
                            $tail = $delta | Select-Object -Last $TailLines
                            Publish-Mycel "psmux/orchestrate/$Session/worker/$id/output" @{
                                lines  = @($tail)
                                tail_n = $tail.Count
                            }
                            Scan-Milestones $id $delta
                        }
                    }
                }
                $lastCapture[$paneId] = $nowLines
            }
        }
    }

    if ($allTerminal -and $workerCount -gt 0) {
        Publish-Mycel "psmux/orchestrate/$Session/run/completed" @{
            elapsed_secs = [int]((Get-Date) - $startTime).TotalSeconds
            workers      = $workerCount
            failed       = $failedCount
            skipped      = $skippedCount
        }
        Write-Host "`nAll workers terminal — observer exiting." -ForegroundColor Cyan
        break
    }

    Start-Sleep -Milliseconds $PollMs
}
