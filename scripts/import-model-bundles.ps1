param(
    [Parameter(Mandatory = $true)][string]$SourceModelStore,
    [string]$DestinationModelStore = (Join-Path (Split-Path -Parent $PSScriptRoot) 'modelstore')
)
$ErrorActionPreference = 'Stop'
$sourceRoot = (Resolve-Path -LiteralPath $SourceModelStore).Path
$destinationRoot = [IO.Path]::GetFullPath($DestinationModelStore)
if ($sourceRoot.TrimEnd('\') -eq $destinationRoot.TrimEnd('\')) {
    throw 'Source and destination model stores must differ.'
}
New-Item -ItemType Directory -Path $destinationRoot -Force | Out-Null
foreach ($bundle in @('slow-r50-ava-v2.2', 'vosk-model-small-cn-0.22')) {
    $sourceBundle = Join-Path $sourceRoot $bundle
    $destinationBundle = Join-Path $destinationRoot $bundle
    if (-not (Test-Path -LiteralPath $sourceBundle -PathType Container)) {
        throw "Required source bundle is missing: $bundle"
    }
    foreach ($sourceFile in (Get-ChildItem -LiteralPath $sourceBundle -File -Recurse)) {
        $relative = [IO.Path]::GetRelativePath($sourceBundle, $sourceFile.FullName)
        $destinationFile = [IO.Path]::GetFullPath((Join-Path $destinationBundle $relative))
        if (-not $destinationFile.StartsWith($destinationRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Model destination escaped the selected model store.'
        }
        $sourceHash = (Get-FileHash -LiteralPath $sourceFile.FullName -Algorithm SHA256).Hash
        if (Test-Path -LiteralPath $destinationFile) {
            if ((Get-FileHash -LiteralPath $destinationFile -Algorithm SHA256).Hash -ne $sourceHash) {
                throw "Existing destination differs; preserved without overwriting: $relative"
            }
        } else {
            New-Item -ItemType Directory -Path (Split-Path -Parent $destinationFile) -Force | Out-Null
            Copy-Item -LiteralPath $sourceFile.FullName -Destination $destinationFile
            if ((Get-FileHash -LiteralPath $destinationFile -Algorithm SHA256).Hash -ne $sourceHash) {
                throw "Copied model checksum mismatch: $relative"
            }
        }
    }
    Write-Output "Verified model bundle: $bundle"
}
