#requires -Version 5.1
# Analyze workload_*.jsonl and sys_metrics_*.jsonl in a run directory.
# Example: .\scripts\analyze.ps1 --log-dir "D:\...\runs\serve-..."
$ErrorActionPreference = 'Stop'
$suiteRoot = Split-Path -Parent $PSScriptRoot
$repoRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $suiteRoot))
$ninferRoot = if ($env:NINFER_ROOT) { $env:NINFER_ROOT } elseif (Test-Path -LiteralPath (Join-Path $repoRoot 'configs\hyv3-iq2.ini')) { $repoRoot } else { Join-Path (Split-Path -Parent $suiteRoot) 'ninfer-all' }
$py = $env:HYV3_PYTHON
if (-not $py) {
    $candidate = Join-Path $ninferRoot '.venv-hyv3\Scripts\python.exe'
    if (Test-Path -LiteralPath $candidate) { $py = $candidate } else { $py = 'python' }
}
& $py -B -X utf8 (Join-Path $suiteRoot 'recorder\analyze.py') @args
exit $LASTEXITCODE
