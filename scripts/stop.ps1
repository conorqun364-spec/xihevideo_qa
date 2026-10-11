[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$entrypoint = [regex]::Escape((Join-Path $projectRoot '.venv\Scripts\xihevideo.exe'))
$pythonPrefix = '(?:(?:"[^"]*[\\/]python(?:w)?\.exe"|[^\s"]*[\\/]python(?:w)?\.exe)\s+)?'
$commandPattern = '^\s*' + $pythonPrefix + '(?:"' + $entrypoint + '"|' + $entrypoint + ')\s+serve(?:\s|$)'
$owners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique)
if ($owners.Count -eq 0) {
    Write-Host "No application is listening on port $Port."
    return
}
$targets = @()
foreach ($ownerId in $owners) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerId"
    if (-not $process -or $process.CommandLine -notmatch $commandPattern) {
        throw "Refusing to stop port $Port because its listener does not belong to this project's xihevideo serve command."
    }
    $targets += $process
}
foreach ($target in $targets) {
    $ownerId = $target.ProcessId
    if ($PSCmdlet.ShouldProcess("XiheVideo process $ownerId on port $Port", 'Stop application')) {
        $current = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerId"
        if (-not $current) { continue }
        if ($current.CreationDate -ne $target.CreationDate -or $current.CommandLine -ne $target.CommandLine) {
            throw 'The listener process changed during inspection. No replacement process was stopped.'
        }
        Stop-Process -Id $ownerId -ErrorAction Stop
        Write-Host "Stopped XiheVideo on port $Port. Interrupted jobs recover on the next start."
    }
}
