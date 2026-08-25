<#
    run_all.ps1 - sequence the pipeline and keep a log of every run.

    Run from the project root with the virtual environment active:

        .\.venv313\Scripts\Activate.ps1
        .\run_all.ps1 -Stage analysis

    Stages
        collect    01-09   scrape, score, pull returns.  ~12 hours, ~$29.
        panels     10-11   build the analysis and backtest panels.  seconds.
        core       12-18   the core results.  minutes.
        extended   19-27   tables 5.0, 5.2, 5.4, 5.6 and appendices B, E, G, I.
        analysis   10-27   everything after collection (the usual choice).
        all        01-27   from nothing.
        tone       28-29   the optional full-corpus tone rescore. COSTS ~$29,
                           and prompts before spending. Not part of any other
                           stage, because it is an extension rather than a
                           reproduction of the dissertation as written.

    Every script's console output is tee'd to outputs\logs\<script>.log, so a
    reproduction leaves an auditable trail rather than a scrollback buffer.

    The script STOPS at the first failure. A later step reading a file an
    earlier step never wrote produces confusing errors, so failing fast is the
    point.

    Two steps are deliberately excluded from every stage because they need a
    decision from you:
      06_score_machine.py       spends about $29 - included in `collect` and
                                `all` only, and it prompts before starting.
      26_filter_audit.py        needs 300 titles coded by hand between its two
                                passes; run it yourself with --draw then --score.
#>

[CmdletBinding()]
param(
    [ValidateSet('collect', 'panels', 'core', 'extended', 'analysis', 'all', 'tone')]
    [string]$Stage = 'analysis',

    [switch]$ContinueOnError
)

# Deliberately NOT 'Stop'. Windows PowerShell 5.1 wraps a native command's
# stderr in ErrorRecords when you redirect with 2>&1, so under 'Stop' a single
# harmless Python warning would abort the whole run. Failures are detected from
# $LASTEXITCODE instead, which is the honest signal.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$logDir = Join-Path $root 'outputs\logs'
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Force $logDir | Out-Null }

$collect = @(
    '01_resolve_tickers.py', '02_scrape_index.py', '03_filter_relevance.py',
    '04_fetch_fulltext.py', '05_add_category.py', '06_score_machine.py',
    '07_score_baseline.py', '08_pull_returns.py', '09_pull_daily.py'
)

$panels = @('10_build_panel.py', '11_build_bt_panel.py')
$core = @(
    '12_reg_core.py', '13_reg_inference.py', '14_reg_equivalence_power.py',
    '15_betaA_decomposition.py', '16_backtest_reversal.py',
    '17_black_litterman.py', '18_show_all_results.py'
)

# 22 runs before 20 and 24: both consume the chunked comparison view it builds.
$extended = @(
    '19_descriptives.py', '22_finbert_chunked.py', '20_robustness_table.py',
    '21_event_study.py', '23_matched_prompt_pilot.py', '24_reliability.py',
    '25_contamination_split.py', '27_bl_sensitivity.py',
    '30_reconcile_counts.py'
)

# Costs money and changes the construct, so it is opt-in and never bundled.
$tone = @('28_score_machine_tone.py', '29_tone_view_analysis.py')

switch ($Stage) {
    'collect'  { $scripts = $collect }
    'panels'   { $scripts = $panels }
    'core'     { $scripts = $core }
    'extended' { $scripts = $extended }
    'analysis' { $scripts = $panels + $core + $extended }
    'all'      { $scripts = $collect + $panels + $core + $extended }
    'tone'     { $scripts = $tone }
}

# --- pre-flight ----------------------------------------------------------- #

$py = (Get-Command python -ErrorAction SilentlyContinue)
if ($null -eq $py) {
    Write-Host "python not found on PATH. Activate the virtual environment first:" -ForegroundColor Red
    Write-Host "    .\.venv313\Scripts\Activate.ps1"
    exit 1
}
Write-Host "Python: $($py.Source)" -ForegroundColor DarkGray

if ($scripts -contains '28_score_machine_tone.py') {
    Write-Host ""
    Write-Host "28_score_machine_tone.py re-scores the corpus with a TONE prompt and costs" -ForegroundColor Yellow
    Write-Host "about `$29. It writes to a separate archive and does NOT touch" -ForegroundColor Yellow
    Write-Host "machine_scores.jsonl, so the main specification is unaffected." -ForegroundColor Yellow
    Write-Host "Check the cost first with:  python scripts8_score_machine_tone.py --estimate" -ForegroundColor Yellow
    $answer = Read-Host "Type YES to include it, anything else to skip it"
    if ($answer -ne 'YES') {
        $scripts = $scripts | Where-Object { $_ -ne '28_score_machine_tone.py' }
        Write-Host "Skipping 28_score_machine_tone.py." -ForegroundColor DarkGray
    }
}

if ($scripts -contains '06_score_machine.py') {
    Write-Host ""
    Write-Host "06_score_machine.py will call the OpenAI API and costs about `$29 for a" -ForegroundColor Yellow
    Write-Host "full corpus. It resumes from machine_scores.jsonl and never re-charges" -ForegroundColor Yellow
    Write-Host "for an announcement already scored." -ForegroundColor Yellow
    $answer = Read-Host "Type YES to include it, anything else to skip it"
    if ($answer -ne 'YES') {
        $scripts = $scripts | Where-Object { $_ -ne '06_score_machine.py' }
        Write-Host "Skipping 06_score_machine.py." -ForegroundColor DarkGray
    }
}

# --- run ------------------------------------------------------------------ #

$started = Get-Date
$results = @()

foreach ($s in $scripts) {
    $path = Join-Path $root "scripts\$s"
    if (-not (Test-Path $path)) {
        Write-Host "MISSING: scripts\$s" -ForegroundColor Red
        continue
    }
    $log = Join-Path $logDir ($s -replace '\.py$', '.log')
    Write-Host ""
    Write-Host ("=" * 72)
    Write-Host "  $s" -ForegroundColor Cyan
    Write-Host ("=" * 72)

    $t0 = Get-Date
    & python $path 2>&1 | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)

    $results += [pscustomobject]@{ Script = $s; ExitCode = $code; Minutes = $mins }

    if ($code -ne 0) {
        Write-Host "FAILED ($s, exit $code). Log: outputs\logs\$($s -replace '\.py$', '.log')" -ForegroundColor Red
        if (-not $ContinueOnError) {
            Write-Host "Stopping. Re-run with -ContinueOnError to push past failures." -ForegroundColor Red
            break
        }
    }
    else {
        Write-Host "ok  ($mins min)  ->  outputs\logs\$($s -replace '\.py$', '.log')" -ForegroundColor Green
    }
}

# --- summary -------------------------------------------------------------- #

Write-Host ""
Write-Host ("=" * 72)
Write-Host "  SUMMARY  (stage: $Stage, total $([math]::Round(((Get-Date) - $started).TotalMinutes, 1)) min)"
Write-Host ("=" * 72)
$results | Format-Table -AutoSize

$failed = @($results | Where-Object { $_.ExitCode -ne 0 })
if ($failed.Count -gt 0) {
    Write-Host "$($failed.Count) script(s) failed." -ForegroundColor Red
    exit 1
}

Write-Host "All scripts completed." -ForegroundColor Green
Write-Host "Tables in outputs\tables, figures in outputs\figures, logs in outputs\logs."
Write-Host ""
Write-Host "Still to run by hand:" -ForegroundColor Yellow
Write-Host "  python scripts\26_filter_audit.py --draw     (then code 300 titles)"
Write-Host "  python scripts\26_filter_audit.py --score"
