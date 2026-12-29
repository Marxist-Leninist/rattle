<#
.SYNOPSIS
    Verified Windows installer for ScAGI / Rattle.
.DESCRIPTION
    Verifies SHA256SUMS, installs rattle.exe, rattle_host.dll, std\, lib\, VERSION.txt,
    SHA256SUMS, and rattle-win.ps1 together into one trusted folder, runs a live smoke test,
    and optionally adds the install folder to the user's PATH.
.EXAMPLE
    .\install.ps1
    .\install.ps1 -Dest D:\SG\rattle-windows -AddToPath
#>
param(
    [string]$Dest = (Join-Path $env:LOCALAPPDATA 'Rattle'),
    [switch]$AddToPath
)
$ErrorActionPreference = 'Stop'
$src = $PSScriptRoot

Write-Host "Verifying SHA256SUMS in $src..."
& (Join-Path $src 'rattle-win.ps1') check-hashes

$srcResolved = (Resolve-Path $src).Path.TrimEnd('\')
New-Item -ItemType Directory -Force $Dest | Out-Null
$dstResolved = (Resolve-Path $Dest).Path.TrimEnd('\')

if ($srcResolved -ine $dstResolved) {
    foreach ($item in 'rattle.exe', 'rattle_host.dll', 'emit_ptx.exe', 'gpu.exe', 'cargo-rattle.exe', 'cargo-rattle', 'cargo_rattle.py', 'cargo-rattle.cmd', 'VERSION.txt', 'SHA256SUMS', 'rattle-win.ps1', 'install.ps1', 'windows_prove.py') {
        $p = Join-Path $src $item
        if (Test-Path $p) { Copy-Item -Force $p (Join-Path $Dest $item) }
    }
    foreach ($dir in 'std', 'lib') {
        $dp = Join-Path $src $dir
        if (Test-Path $dp) {
            $target = Join-Path $Dest $dir
            if (Test-Path $target) { Remove-Item -Recurse -Force $target }
            Copy-Item -Recurse -Force $dp $target
        }
    }
}

Write-Host "Verifying installed bundle in $Dest..."
& (Join-Path $Dest 'rattle-win.ps1') check-hashes
& (Join-Path $Dest 'rattle.exe') --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Installed rattle.exe --help failed with exit code $LASTEXITCODE" }
if (Test-Path (Join-Path $Dest 'emit_ptx.exe')) {
    & (Join-Path $Dest 'emit_ptx.exe') --print target-list | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Installed emit_ptx.exe --print target-list failed with exit code $LASTEXITCODE" }
}

if ($AddToPath) {
    $cur = [Environment]::GetEnvironmentVariable('Path', 'User')
    $parts = @($cur -split ';' | Where-Object { $_ })
    if ($parts -notcontains $dstResolved) {
        [Environment]::SetEnvironmentVariable('Path', (($parts + $dstResolved) -join ';'), 'User')
        Write-Host "Added $dstResolved to User PATH (open a new shell to pick it up)."
    }
}

Write-Host "Installed ScAGI/Rattle Windows bundle cleanly to $dstResolved." -ForegroundColor Green
& (Join-Path $Dest 'rattle-win.ps1') version
