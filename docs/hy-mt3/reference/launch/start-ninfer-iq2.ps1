#requires -Version 5.1
<#
.SYNOPSIS
  Start NInfer serving HY-MT3-30B-A3B IQ2 at the measured optimal 12-lane point.

.DESCRIPTION
  Parameters follow the current production recipe in docs/hy-mt3/product/hyv3.md:
    12 concurrent requests, 16,384-token context, 40,960-token INT8 KV pool
    (640 pages), 2,048-token prefill chunks, one decode round per prefill chunk,
    device-resident experts, no thinking, 1,536 default output tokens, CUDA Graphs on.
  The -PrefixCacheMiB option selects the HYV3 shared 64-token prefix cache
  (default 1 MiB for the measured shared-prefix deployment; use 0 to disable).
  It only helps workloads whose requests share a prompt prefix.
  Sampling follows the official HY-MT3 recommendation: temperature 0.7, top-p 1.0,
  top-k 64 (NInfer's widest candidate set), min-p 0, no penalties.
  CORS is on for browser clients.

  The server runs in the foreground; press Ctrl+C to stop.

.EXAMPLE
  pwsh -NoLogo -NoProfile -File .\docs\hy-mt3\reference\launch\start-ninfer-iq2.ps1

.EXAMPLE
  pwsh -NoLogo -NoProfile -File .\docs\hy-mt3\reference\launch\start-ninfer-iq2.ps1 -Port 30002 -Temperature 0

.EXAMPLE
  pwsh -NoLogo -NoProfile -File .\docs\hy-mt3\reference\launch\start-ninfer-iq2.ps1 -BindAddress 0.0.0.0

.EXAMPLE
  pwsh -NoLogo -NoProfile -File .\docs\hy-mt3\reference\launch\start-ninfer-iq2.ps1 -PrefixCacheMiB 0
#>
[CmdletBinding()]
param(
    [string]$Server,
    [string]$Model,
    [string]$BindAddress = '127.0.0.1',
    [ValidateRange(1, 65535)]
    [int]$Port = 30000,
    [string]$ModelId = 'hy-mt3-30b-a3b',
    [ValidateRange(0.0, 100.0)]
    [double]$Temperature = 0.7,
    [ValidateRange(0, 65535)]
    [int]$PrefixCacheMiB = 1,
    [switch]$NoCors,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..\..'))
if (-not $Server) { $Server = Join-Path $RepoRoot 'build-hyv3-ab\apps\Release\ninfer-serve.exe' }
if (-not $Model) { $Model = Join-Path $RepoRoot 'models\hyv3\validated\Hy-MT3-30B-A3B-IQ2.ninfer' }

foreach ($item in @(
        @{ Name = 'Server'; Path = $Server },
        @{ Name = 'Model'; Path = $Model })) {
    if (-not (Test-Path -LiteralPath $item.Path -PathType Leaf)) {
        throw "$($item.Name) not found: $($item.Path)"
    }
}

$temperatureText = $Temperature.ToString('0.###', [System.Globalization.CultureInfo]::InvariantCulture)
$serverArgs = @(
    $Model
    '--host', $BindAddress
    '--port', "$Port"
    '--model-id', $ModelId
    '--max-context', '16384'
    '--max-concurrency', '12'
    '--kv-capacity', '40960'
    '--kv-dtype', 'int8'
    '--expert-residency', 'device'
    '--prefill-chunk', '2048'
    '--decode-rounds-per-prefill', '1'
    '--no-thinking'
    '--default-max-tokens', '1536'
    '--temperature', $temperatureText
    '--top-p', '1.0'
    '--top-k', '64'
    '--min-p', '0.0'
    '--presence-penalty', '0.0'
    '--frequency-penalty', '0.0'
)
if ($PrefixCacheMiB -gt 0) {
    $serverArgs += @('--prefix-cache-mib', "$PrefixCacheMiB")
}
if (-not $NoCors) {
    $serverArgs += '--cors'
}

$urlHost = if ($BindAddress -eq '0.0.0.0' -or $BindAddress -eq '::') { '127.0.0.1' } else { $BindAddress }
Write-Host 'NInfer HYV3 HY-MT3-30B-A3B IQ2 - tuned 12-lane operating point'
Write-Host "  server   : $Server"
Write-Host "  model    : $Model"
Write-Host "  endpoint : http://${urlHost}:$Port/v1  (model id: $ModelId)"
Write-Host '  limits   : concurrency 12, context 16384, KV 40960 INT8 tokens, prefill chunk 2048, default max_tokens 1536'
$prefixText = if ($PrefixCacheMiB -gt 0) { "$PrefixCacheMiB MiB shared 64-token prefix cache" } else { 'off' }
Write-Host "  prefix   : $prefixText"
Write-Host "  sampling : temperature $temperatureText, top_p 1.0, top_k 64, min_p 0.0"

if ($DryRun) {
    Write-Host ('command  : ' + $Server + ' ' + ($serverArgs -join ' '))
    exit 0
}

& $Server @serverArgs
exit $LASTEXITCODE
