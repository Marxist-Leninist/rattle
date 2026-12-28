<#
.SYNOPSIS
    100% Native Windows self-build for Rattle (NO WSL, NO Linux machine required).
.DESCRIPTION
    Rebuilds rattle.exe (and optionally rattle_host.dll via Cargo) natively on Windows x86-64.
    If -Seed is not provided, automatically looks for a local prebuilt bundle or offers
    to fetch one from GitHub Releases via tools\fetch-prebuilt.ps1.
.EXAMPLE
    .\rattle\bootstrap\windows-native.ps1 -Seed D:\SG\rattle-windows -VerifySelfHost
.EXAMPLE
    .\rattle\bootstrap\windows-native.ps1 -Seed D:\SG\rattle-windows -RebuildHostDll -VerifySelfHost
#>
param(
    [string]$Seed = '',
    [string]$Out = '',
    [string]$Antt = '',
    [switch]$WholeProgram,
    [switch]$VerifySelfHost,
    [switch]$RebuildHostDll,
    [switch]$AutoFetchSeed
)
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$pyScript = Join-Path $PSScriptRoot 'windows_native.py'

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python 3.10+ is required on PATH to run native Windows self-build."
}

if (-not $Seed) {
    $candidates = @(
        (Join-Path $repoRoot 'rattle\build\windows'),
        (Join-Path $repoRoot 'prebuilt\windows-x86_64'),
        (Join-Path $env:LOCALAPPDATA 'Rattle'),
        'D:\SG\rattle-windows'
    )
    foreach ($c in $candidates) {
        if ((Test-Path (Join-Path $c 'rattle.exe')) -and (Test-Path (Join-Path $c 'rattle_host.dll'))) {
            $Seed = $c
            break
        }
    }
    if (-not $Seed -and $AutoFetchSeed) {
        $fetchScript = Join-Path $repoRoot 'tools\fetch-prebuilt.ps1'
        $Seed = Join-Path $repoRoot 'prebuilt\windows-x86_64'
        & $fetchScript -Dest $Seed
    }
    if (-not $Seed) {
        throw "No seed rattle.exe + rattle_host.dll found. Run .\tools\fetch-prebuilt.ps1 first or pass -Seed PATH."
    }
}

$pyArgs = @($pyScript, '--seed', $Seed)
if ($Out) { $pyArgs += @('--out', $Out) }
if ($Antt) { $pyArgs += @('--antt', $Antt) }
if ($WholeProgram) { $pyArgs += '--whole-program' }
if ($VerifySelfHost) { $pyArgs += '--verify-self-host' }
if ($RebuildHostDll) { $pyArgs += '--rebuild-host-dll' }

Write-Host "windows-native.ps1: using seed $Seed (pure Windows native, zero WSL)"
& python @pyArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
