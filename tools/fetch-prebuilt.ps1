<#
.SYNOPSIS
    Download and SHA-256-verify prebuilt Rattle Windows x86-64 binaries from GitHub Releases (ZERO WSL).
.DESCRIPTION
    Fetches rattle-windows-x86_64.zip + SHA256SUMS from Marxist-Leninist/rattle (or Marxist-Leninist/rattle-private
    / Marxist-Leninist/raf), verifies SHA-256 hashes, unpacks rattle.exe, rattle_host.dll, emit_ptx.exe (sm_70/sm_75/sm_80/sm_90),
    gpu.exe (CUDA driver + CUDA Graphs), cargo-rattle.exe + scripts (--image <DLL>, ptx, prove), std\, lib\,
    VERSION.txt, SHA256SUMS, rattle-win.ps1, and install.ps1 together, and verifies rattle.exe + emit_ptx.exe.
    Pass -Tag rattle-f to fetch the LatentHorizonAI/rattle-f@4a0e471720 MSVC -O3 bundle
    (rattle-f-2026.12.29-win-linux, with .bodies/.optimized std + Wine 11.23 verification).
.EXAMPLE
    .\tools\fetch-prebuilt.ps1
    .\tools\fetch-prebuilt.ps1 -Repo Marxist-Leninist/rattle -Tag latest -Dest D:\SG\rattle-windows
    .\tools\fetch-prebuilt.ps1 -Repo Marxist-Leninist/rattle -Tag rattle-f -Dest D:\SG\rattle-f-windows
#>
param(
    [string]$Repo = 'Marxist-Leninist/rattle',
    [string]$Tag = 'latest',
    [string]$Dest = '',
    [switch]$AddToPath
)
$ErrorActionPreference = 'Stop'

if ($Tag -eq 'rattle-f') {
    $Tag = 'rattle-f-2026.12.29-win-linux'
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Dest) { $Dest = Join-Path $repoRoot 'prebuilt\windows-x86_64' }

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("rattle_fetch_" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force $tmp | Out-Null

try {
    $zipPath = Join-Path $tmp 'rattle-windows-x86_64.zip'
    $sumPath = Join-Path $tmp 'SHA256SUMS'

    if (Get-Command gh -ErrorAction SilentlyContinue) {
        Write-Host "Fetching prebuilt Windows bundle via gh from $Repo ($Tag)..."
        if ($Tag -eq 'latest') {
            & gh release download --repo $Repo --pattern 'rattle-windows-x86_64.zip' --pattern 'SHA256SUMS' --dir $tmp
        } else {
            & gh release download $Tag --repo $Repo --pattern 'rattle-windows-x86_64.zip' --pattern 'SHA256SUMS' --dir $tmp
        }
        if ($LASTEXITCODE -ne 0) { throw "gh release download failed (run 'gh auth login' for private repos, or pass -Repo Marxist-Leninist/rattle)" }
    } else {
        $base = if ($Tag -eq 'latest') { "https://github.com/$Repo/releases/latest/download" } else { "https://github.com/$Repo/releases/download/$Tag" }
        $headers = @{}
        if ($env:GITHUB_TOKEN) { $headers['Authorization'] = "Bearer $($env:GITHUB_TOKEN)" }
        Write-Host "Fetching prebuilt Windows bundle via HTTPS from $base..."
        Invoke-WebRequest -Uri "$base/rattle-windows-x86_64.zip" -OutFile $zipPath -Headers $headers
        Invoke-WebRequest -Uri "$base/SHA256SUMS" -OutFile $sumPath -Headers $headers
    }

    # Verify outer zip SHA256 against release SHA256SUMS
    $wantLine = (Get-Content $sumPath | Where-Object { $_ -match 'rattle-windows-x86_64\.zip$' } | Select-Object -First 1)
    if (-not $wantLine) { throw "SHA256SUMS did not list rattle-windows-x86_64.zip" }
    $wantHash = ($wantLine -split '\s+')[0].ToLowerInvariant()
    $gotHash  = (Get-FileHash -Algorithm SHA256 -Path $zipPath).Hash.ToLowerInvariant()
    if ($gotHash -ne $wantHash) { throw "ZIP SHA-256 mismatch! want=$wantHash got=$gotHash" }
    Write-Host "ZIP SHA-256 verified: $gotHash" -ForegroundColor Green

    $unpack = Join-Path $tmp 'unpacked'
    Expand-Archive -Path $zipPath -DestinationPath $unpack -Force
    $inner = Join-Path $unpack 'rattle-windows-x86_64'
    if (-not (Test-Path (Join-Path $inner 'rattle.exe'))) { $inner = $unpack }

    $installArgs = @{ Dest = $Dest }
    if ($AddToPath) { $installArgs['AddToPath'] = $true }
    & (Join-Path $inner 'install.ps1') @installArgs
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
