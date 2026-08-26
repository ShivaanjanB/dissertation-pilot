<#
    watch_progress.ps1 - live view of the rebuild.

    Open a NEW PowerShell window (this does not need the virtual environment)
    and run:

        cd ~\diss-recovered\dissertation-pilot
        .\watch_progress.ps1

    Refreshes every few seconds. Ctrl+C to quit - that stops the VIEW only,
    never the rebuild itself, which runs in its own process.

    Reads the log files the chain writes. It does not touch the data, so it is
    safe to open, close and reopen as often as you like.
#>

[CmdletBinding()]
param(
    [int]$RefreshSeconds = 5
)

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$logDir = Join-Path $root 'outputs\logs'

# step name -> friendly label, total units, and the regex that finds progress
$steps = @{
    '02_scrape_index'     = @{ Label = 'RNS index scrape';    Pattern = '^\[(\d+)/(\d+)\]' }
    '04_fetch_fulltext'   = @{ Label = 'Full-text fetch';     Pattern = '^\s+(\d+)/(\d+)\s' }
    '07_score_baseline'   = @{ Label = 'FinBERT scoring';     Pattern = '^\s+(\d+)/(\d+)\s' }
    '06_score_machine'    = @{ Label = 'GPT-4o scoring';      Pattern = '^(\d+)/(\d+)\s' }
    '22_finbert_chunked'  = @{ Label = 'Chunked FinBERT';     Pattern = '^\s+(\d+)/(\d+)\s' }
    '28_score_machine_tone' = @{ Label = 'GPT-4o tone scoring'; Pattern = '^\s+(\d+)/(\d+)\s' }
}

function Get-Bar {
    param([double]$Fraction, [int]$Width = 44)
    if ($Fraction -lt 0) { $Fraction = 0 }
    if ($Fraction -gt 1) { $Fraction = 1 }
    $filled = [int][math]::Round($Fraction * $Width)
    $empty = $Width - $filled
    return ('#' * $filled) + ('.' * $empty)
}

function Get-CurrentStep {
    $chain = Join-Path $logDir '_chain.log'
    if (-not (Test-Path $chain)) { return $null }
    $lines = Get-Content $chain -ErrorAction SilentlyContinue
    $current = $null
    foreach ($l in $lines) {
        if ($l -match '^CHAIN-START\s+(\S+?)\.py') { $current = $Matches[1] }
        if ($l -match '^CHAIN-OK\s+(\S+?)\.py')    { $current = $null }
    }
    return $current
}

$startedWatching = Get-Date

while ($true) {
    Clear-Host
    Write-Host ''
    Write-Host '  DISSERTATION REBUILD - live view' -ForegroundColor Cyan
    Write-Host "  $(Get-Date -Format 'HH:mm:ss')   (Ctrl+C closes this view; the rebuild keeps running)" -ForegroundColor DarkGray
    Write-Host ('  ' + ('=' * 68)) -ForegroundColor DarkGray

    # ---- chain history ------------------------------------------------- #
    $chain = Join-Path $logDir '_chain.log'
    if (Test-Path $chain) {
        foreach ($l in (Get-Content $chain -ErrorAction SilentlyContinue)) {
            if ($l -match '^CHAIN-OK\s+(\S+)\s+in\s+(\d+)\s+min') {
                Write-Host ("    [done] {0,-26} {1,3} min" -f $Matches[1], $Matches[2]) -ForegroundColor Green
            }
            elseif ($l -match '^CHAIN-FAIL\s+(\S+)') {
                Write-Host ("    [FAIL] {0}" -f $Matches[1]) -ForegroundColor Red
            }
            elseif ($l -match '^CHAIN-CORPUS-READY') {
                Write-Host '    [CORPUS READY]' -ForegroundColor Green
            }
        }
    }
    else {
        Write-Host '    (no chain log yet)' -ForegroundColor DarkGray
    }

    # ---- current step --------------------------------------------------- #
    $step = Get-CurrentStep
    Write-Host ('  ' + ('-' * 68)) -ForegroundColor DarkGray

    if ($null -eq $step) {
        Write-Host '    No step currently running.' -ForegroundColor Yellow
    }
    else {
        $meta = $steps[$step]
        $label = $step
        if ($null -ne $meta) { $label = $meta.Label }
        Write-Host ("    RUNNING: {0}   ({1})" -f $label, $step) -ForegroundColor Yellow

        $stepLog = Join-Path $logDir "$step.log"
        if (Test-Path $stepLog) {
            $tail = Get-Content $stepLog -Tail 400 -ErrorAction SilentlyContinue
            $done = 0; $total = 0; $lastLine = ''
            if ($null -ne $meta) {
                foreach ($l in $tail) {
                    if ($l -match $meta.Pattern) {
                        $done = [int]$Matches[1]
                        $total = [int]$Matches[2]
                        $lastLine = $l.Trim()
                    }
                }
            }

            if ($total -gt 0) {
                $frac = $done / $total
                $bar = Get-Bar -Fraction $frac
                Write-Host ''
                Write-Host ("    [{0}] {1,5:P0}" -f $bar, $frac) -ForegroundColor Cyan
                Write-Host ("    {0:N0} of {1:N0}" -f $done, $total)

                # Firms vary ~20x in announcement count, so the firm counter
                # lurches and reads as stalling. Announcements are the unit of
                # work that actually ticks steadily - show that too.
                if ($step -eq '02_scrape_index') {
                    $anns = 0
                    foreach ($l in $tail) {
                        if ($l -match ':\s+(\d+)\s+anns') { $anns += [int]$Matches[1] }
                    }
                    if ($anns -gt 0) {
                        $af = [math]::Min(1.0, $anns / 200884.0)
                        # Force invariant culture: this machine's locale groups
                        # digits Indian-style (1,60,751), which reads oddly next
                        # to the 200,884 it is being compared with.
                        $inv = [Globalization.CultureInfo]::InvariantCulture
                        Write-Host ("    [{0}] {1,5:P0}  announcements" -f (Get-Bar -Fraction $af), $af) -ForegroundColor DarkCyan
                        Write-Host ("    $($anns.ToString('N0', $inv)) of ~200,884 (the draft's total)") -ForegroundColor DarkGray
                    }
                }

                # elapsed / ETA straight from the script's own output
                if ($lastLine -match '(\d+)\s*m(in)?\s+elapsed') {
                    $el = [int]$Matches[1]
                    Write-Host ("    elapsed {0} min" -f $el) -NoNewline
                }
                if ($lastLine -match '~\s*(\d+)\s*m?(in)?\s+left') {
                    $left = [int]$Matches[1]
                    $eta = (Get-Date).AddMinutes($left)
                    Write-Host ("    remaining ~{0} min   (done about {1})" -f $left, $eta.ToString('HH:mm'))
                }
                else { Write-Host '' }
            }

            Write-Host ''
            Write-Host '    latest output:' -ForegroundColor DarkGray
            $show = $tail | Where-Object { $_.Trim() -ne '' } | Select-Object -Last 4
            foreach ($l in $show) {
                $txt = $l.Trim()
                if ($txt.Length -gt 66) { $txt = $txt.Substring(0, 66) }
                Write-Host ("      $txt") -ForegroundColor DarkGray
            }
        }
    }

    # ---- artefacts ------------------------------------------------------ #
    Write-Host ('  ' + ('-' * 68)) -ForegroundColor DarkGray
    $raw = Join-Path $root 'data_raw'
    $pages = 0
    if (Test-Path $raw) {
        $pages = @([System.IO.Directory]::EnumerateFiles($raw, '*.html', 'AllDirectories')).Count
    }
    Write-Host ("    cached pages: {0:N0}" -f $pages)

    $inter = Join-Path $root 'data_intermediate'
    $want = @(
        @{ F = 'universe_final.csv';             L = '01 universe' },
        @{ F = 'returns_panel_universe.parquet'; L = '08 returns' },
        @{ F = 'daily_returns.parquet';          L = '09 daily' },
        @{ F = 'rns_index_universe.parquet';     L = '02 index' },
        @{ F = 'rns_fulltext_universe.parquet';  L = '04 full text' },
        @{ F = 'baseline_scores.jsonl';          L = '07 FinBERT' },
        @{ F = 'machine_scores.jsonl';           L = '06 GPT-4o' },
        @{ F = 'analysis_panel_universe.parquet'; L = '10 panel' }
    )
    $line = '    '
    foreach ($w in $want) {
        $p = Join-Path $inter $w.F
        if (Test-Path $p) { $line += "[x] $($w.L)   " } else { $line += "[ ] $($w.L)   " }
    }
    Write-Host $line
    Write-Host ('  ' + ('=' * 68)) -ForegroundColor DarkGray
    Write-Host ("  watching for $([int]((Get-Date) - $startedWatching).TotalMinutes) min - refresh every ${RefreshSeconds}s") -ForegroundColor DarkGray

    Start-Sleep -Seconds $RefreshSeconds
}
