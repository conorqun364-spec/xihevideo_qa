param(
    [int]$Port = 8765,
    [string[]]$ConfigFile = @(),
    [switch]$ReuseReferenceConfig,
    [ValidateSet('sqlite', 'milvus')]
    [string]$VectorBackend = 'sqlite',
    [switch]$SkipMilvus,
    [string]$MilvusProject = 'xihevideo-causal-qa-final',
    [string]$EtcdDataDirectory = ''
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use. Specify -Port with an unused port."
}
$referenceFiles = if ($ReuseReferenceConfig) {
    @('E:\code\my_code\XiHeRAG\.env', 'E:\code\my_code\XiheVideo\.env')
} else { @() }
$localFiles = if (Test-Path -LiteralPath '.env') { @((Join-Path $projectRoot '.env')) } else { @() }
$ConfigFile = @($referenceFiles) + @($localFiles) + $ConfigFile
foreach ($item in $ConfigFile) {
    if (-not (Test-Path -LiteralPath $item -PathType Leaf)) { throw 'A configured dotenv file does not exist.' }
}
if ($ConfigFile.Count -gt 0) { $env:XIHE_CONFIG_FILES = $ConfigFile -join [IO.Path]::PathSeparator }
$env:XIHE_DATA_DIR = Join-Path $projectRoot 'data'
$runtimeTemp = Join-Path $env:XIHE_DATA_DIR 'temp'
New-Item -ItemType Directory -Path $runtimeTemp -Force | Out-Null
$env:TEMP = $runtimeTemp
$env:TMP = $runtimeTemp
$env:XIHE_PORT = [string]$Port
$env:XIHE_VECTOR_BACKEND = $VectorBackend
foreach ($name in @('no_proxy', 'no_grpc_proxy')) {
    $current = [Environment]::GetEnvironmentVariable($name, 'Process')
    [Environment]::SetEnvironmentVariable($name, (($current, '127.0.0.1', 'localhost') | Where-Object { $_ }) -join ',', 'Process')
}
if ($VectorBackend -eq 'milvus' -and -not $SkipMilvus) {
    docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        docker desktop start --timeout 60
        docker info --format '{{.ServerVersion}}' | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'Docker engine is not ready. Retry after Docker Desktop starts.' }
    }
    $composeFiles = @('-f', 'deploy/compose.milvus.yaml')
    if ($EtcdDataDirectory) {
        $env:XIHE_ETCD_DATA_DIR = (Resolve-Path -LiteralPath $EtcdDataDirectory -ErrorAction Stop).Path
        $composeFiles += @('-f', 'deploy/compose.milvus.ssd.yaml')
    }
    docker compose -p $MilvusProject @composeFiles up -d --wait --wait-timeout 180
    if ($LASTEXITCODE -ne 0) { throw 'Milvus did not pass its startup health check.' }
}
$syncArguments = @('sync', '--locked', '--inexact', '--extra', 'postgres', '--extra', 's3')
if ($VectorBackend -eq 'milvus') { $syncArguments += @('--extra', 'milvus') }
uv @syncArguments
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
Write-Host "XiheVideo: http://127.0.0.1:$Port"
uv run --no-sync xihevideo serve --port $Port
exit $LASTEXITCODE
