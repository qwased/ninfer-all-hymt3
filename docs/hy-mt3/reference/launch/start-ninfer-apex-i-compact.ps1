#requires -Version 5.1
<#
.SYNOPSIS
  Start NInfer serving HY-MT3-30B-A3B APEX-I-Compact at the measured 8-lane point.

.DESCRIPTION
  Parameters follow configs/hyv3-apex-compact.ini and the measured load report in
  docs/hy-mt3/product/hyv3.md:
    8 concurrent requests, 20,480-token context, 22,528-token INT8 KV pool
    (352 pages), 2,048-token prefill chunks, one decode round per prefill chunk,
    device-resident experts, no thinking, 1,536 default output tokens, CUDA Graphs on.
  Measured on 2026-12-27 on an RTX 5070 Ti 16 GB: weights 13,387.9 MiB,
  KV 1089.0 MiB, 161 MiB free after load; the server answered a short request.
  The 20,480-token pool leaves 259 MiB free but peaked at 316 of its 320 pages,
  so an eighth lane could wait for pages and TTFT p95 rose to 3.3 s; 24,576 leaves
  only 61 MiB, and 31,232 does not fit. Keep 22,528 unless -ExpertResidency host
  or disk frees the expert weights. A 2026-12-27 24-request replay at temperature 0
  (5 interleaved pairs) measured 592.2 tok/s aggregate decode, 28.08 s wall and
  1.39 s TTFT p95 here, against 584.4 tok/s, 28.42 s and 3.32 s at 20,480. Nine
  active lanes at 22,528 stayed at 581.5 tok/s but raised TTFT p95 to 5.22 s;
  9-10 active lanes at 24,576 lose CUDA Graphs and fall to 434-438 tok/s. Keep
  concurrency 8. Translation quality of this artifact is not separately measured.

  The -PrefixCacheMiB option selects the HYV3 shared 64-token prefix cache
  (default 1 MiB for the measured 8-lane deployment; use 0 to disable).
  It only helps workloads whose requests share a prompt prefix.
  Sampling follows the official HY-MT3 recommendation: temperature 0.7, top-p 1.0,
  top-k 64 (NInfer's widest candidate set), min-p 0, no penalties.
  CORS is on for browser clients.

  The server runs in the foreground; press Ctrl+C to stop.

.EXAMPLE
  pwsh -NoLogo -NoProfile -File .\docs\hy-mt3\reference\launch\start-ninfer-apex-i-compact.ps1

.EXAMPLE
  pwsh -NoLogo -NoProfile -File .\docs\hy-mt3\reference\launch\start-ninfer-apex-i-compact.ps1 -Port 30002 -Temperature 0

.EXAMPLE
  pwsh -NoLogo -NoProfile -File .\docs\hy-mt3\reference\launch\start-ninfer-apex-i-compact.ps1 -ExpertResidency host

.EXAMPLE
  pwsh -NoLogo -NoProfile -File .\docs\hy-mt3\reference\launch\start-ninfer-apex-i-compact.ps1 -BindAddress 0.0.0.0 -PrefixCacheMiB 0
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
    [ValidateSet('device', 'host', 'disk')]
    [string]$ExpertResidency = 'device',
    [switch]$NoCors,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..\..'))
if (-not $Server) { $Server = Join-Path $RepoRoot 'build-hyv3-ab\apps\Release\ninfer-serve.exe' }
if (-not $Model) { $Model = Join-Path $RepoRoot 'models\hyv3\validated\Hy-MT3-30B-A3B-APEX-I-Compact.ninfer' }

foreach ($item in @(
        @{ Name = 'Server'; Path = $Server },
        @{ Name = 'Model'; Path = $Model })) {
    if (-not (Test-Path -LiteralPath $item.Path -PathType Leaf)) {
        throw "$($item.Name) not found: $($item.Path)"
    }
}

$temperatureText = $Temperature.ToString('0.###', [System.Globalization.CultureInfo]::InvariantCulture)
$maxContext = 20480
$maxConcurrency = 8
$kvCapacity = 22528
$serverArgs = @(
    $Model
    '--host', $BindAddress
    '--port', "$Port"
    '--model-id', $ModelId
    '--max-context', "$maxContext"
    '--max-concurrency', "$maxConcurrency"
    '--kv-capacity', "$kvCapacity"
    '--kv-dtype', 'int8'
    '--expert-residency', $ExpertResidency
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
Write-Host 'NInfer HYV3 HY-MT3-30B-A3B APEX-I-Compact - measured 8-lane operating point'
Write-Host "  server   : $Server"
Write-Host "  model    : $Model"
Write-Host "  endpoint : http://${urlHost}:$Port/v1  (model id: $ModelId)"
Write-Host "  limits   : concurrency $maxConcurrency, context $maxContext, KV $kvCapacity INT8 tokens, prefill chunk 2048, default max_tokens 1536, experts $ExpertResidency"
Write-Host "  warning  : device experts leave 161 MiB after load; 24,576 leaves 61 MiB and is not recommended"
$prefixText = if ($PrefixCacheMiB -gt 0) { "$PrefixCacheMiB MiB shared 64-token prefix cache" } else { 'off' }
Write-Host "  prefix   : $prefixText"
Write-Host "  sampling : temperature $temperatureText, top_p 1.0, top_k 64, min_p 0.0"

if ($DryRun) {
    Write-Host ('command  : ' + $Server + ' ' + ($serverArgs -join ' '))
    exit 0
}

& $Server @serverArgs
exit $LASTEXITCODE
