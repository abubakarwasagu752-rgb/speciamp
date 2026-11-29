<#
.SYNOPSIS
    Copy generated figures and tables from the cluster back to this PC.

.DESCRIPTION
    Run this in PowerShell on your own machine, not on the cluster. It pulls
    the figures/ and tables/ directories into a dated folder under Downloads,
    then reports what arrived and, for the figures, checks that each one came
    in every format that was asked for.

    The check matters because scp reports success per file. If the cluster run
    skipped a figure for want of an input, scp copies what exists and exits 0,
    so a missing figure looks exactly like a successful transfer unless
    something counts the files.

.PARAMETER Destination
    Where to put the downloaded folder. Defaults to a dated folder in
    Downloads, so a second run never silently overwrites the first.

.PARAMETER Formats
    Which figure formats to expect. A figure missing any of these is listed.

.EXAMPLE
    .\fetch_outputs.ps1

.EXAMPLE
    .\fetch_outputs.ps1 -Destination D:\manuscript\artwork
#>

[CmdletBinding()]
param(
    [string]$RemoteUser = '68090800301@cpe.kmutt.ac.th',
    [string]$RemoteHost = 'ctl01.slurm.cpe.kmutt.ac.th',
    [string]$RemotePath = '/shared/a2-public/abk/speciamp',
    [string]$Destination = (Join-Path $env:USERPROFILE ("Downloads\speciamp-outputs-" + (Get-Date -Format 'yyyyMMdd-HHmm'))),
    [string[]]$Formats = @('png', 'svg', 'pdf', 'tiff')
)

$ErrorActionPreference = 'Stop'
$target = "$RemoteUser@$RemoteHost"

Write-Host "Source      : $target`:$RemotePath" -ForegroundColor Cyan
Write-Host "Destination : $Destination" -ForegroundColor Cyan
Write-Host ''

New-Item -ItemType Directory -Force -Path $Destination | Out-Null

# -r because these are directories; one scp per directory so that a missing
# one on the cluster is reported against its own name rather than failing
# the whole transfer.
foreach ($dir in @('figures', 'tables')) {
    Write-Host "Copying $dir/ ..." -NoNewline
    & scp -r "$target`:$RemotePath/$dir" "$Destination" 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Write-Host ' done' -ForegroundColor Green
    }
    else {
        Write-Host " FAILED (exit $LASTEXITCODE)" -ForegroundColor Red
        Write-Host "  Does $RemotePath/$dir exist? Generate it first with:" -ForegroundColor Yellow
        if ($dir -eq 'figures') {
            Write-Host '    PYTHONPATH=src python scripts/make_figures.py' -ForegroundColor Yellow
        }
        else {
            Write-Host '    PYTHONPATH=src python scripts/make_tables.py' -ForegroundColor Yellow
        }
    }
}

Write-Host ''

# ---- What actually arrived -------------------------------------------------

$figDir = Join-Path $Destination 'figures'
if (Test-Path $figDir) {
    $stems = Get-ChildItem $figDir -File |
        ForEach-Object { [System.IO.Path]::GetFileNameWithoutExtension($_.Name) } |
        Sort-Object -Unique

    Write-Host "Figures ($($stems.Count)):" -ForegroundColor Cyan
    $incomplete = @()
    foreach ($stem in $stems) {
        $have = @()
        foreach ($fmt in $Formats) {
            if (Test-Path (Join-Path $figDir "$stem.$fmt")) { $have += $fmt }
        }
        $missing = $Formats | Where-Object { $_ -notin $have }
        $size = (Get-ChildItem $figDir -Filter "$stem.*" |
            Measure-Object -Property Length -Sum).Sum / 1MB
        $line = '  {0,-8} {1,-26} {2,6:N1} MB' -f $stem, ($have -join ', '), $size
        if ($missing) {
            Write-Host "$line   missing: $($missing -join ', ')" -ForegroundColor Yellow
            $incomplete += $stem
        }
        else {
            Write-Host $line
        }
    }
    if ($incomplete) {
        Write-Host ''
        Write-Host "  $($incomplete.Count) figure(s) arrived incomplete." -ForegroundColor Yellow
        Write-Host '  Check the cluster run: a figure whose input report was' -ForegroundColor Yellow
        Write-Host '  not produced is skipped there, and scp still exits 0.' -ForegroundColor Yellow
    }
}
else {
    Write-Host 'No figures directory arrived.' -ForegroundColor Yellow
}

Write-Host ''

$tabDir = Join-Path $Destination 'tables'
if (Test-Path $tabDir) {
    $csv = @(Get-ChildItem $tabDir -Filter '*.csv')
    $md = @(Get-ChildItem $tabDir -Filter '*.md')
    Write-Host "Tables: $($csv.Count) CSV, $($md.Count) Markdown" -ForegroundColor Cyan
    foreach ($f in ($csv | Sort-Object Name)) {
        # -1 for the header row, so this is the number of data rows.
        $rows = (Get-Content $f.FullName | Measure-Object -Line).Lines - 1
        '  {0,-14} {1,4} rows' -f $f.BaseName, $rows | Write-Host
    }
    if (Test-Path (Join-Path $tabDir 'supplementary.md')) {
        Write-Host '  supplementary.md present' -ForegroundColor Green
    }
}
else {
    Write-Host 'No tables directory arrived.' -ForegroundColor Yellow
}

Write-Host ''
Write-Host "Everything is in: $Destination" -ForegroundColor Green
Write-Host 'For submission: TIFF or PDF for the figures, CSV or Markdown for the tables.'
