param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8766,
    [string[]]$ConfigFile = @(),
    [switch]$ReuseReferenceConfig,
    [switch]$LegacyQueryFlow
)
$ErrorActionPreference = 'Stop'

# Preserve full-span ingestion; optimization changes query execution only.
$env:XIHE_FRAME_SAMPLING_METHOD = 'fps_change'
$env:XIHE_CAPTION_CONCURRENCY = '2'
$env:XIHE_EMBEDDING_BATCH_SIZE = '32'
$env:XIHE_QUERY_OPTIMIZATION_ENABLED = if ($LegacyQueryFlow) { 'false' } else { 'true' }
$env:XIHE_QUERY_VERIFICATION_CONCURRENCY = '2'
$env:XIHE_QUERY_VERIFICATION_BATCH_SIZE = '2'
$env:XIHE_QUERY_MODEL_TIMEOUT_SECONDS = '45'
$env:XIHE_QUERY_TIMEOUT_SECONDS = '180'

& (Join-Path $PSScriptRoot 'start.ps1') -Port $Port -ConfigFile $ConfigFile -ReuseReferenceConfig:$ReuseReferenceConfig
exit $LASTEXITCODE
