<#
.SYNOPSIS
    Friendly 1-command Windows CLI wrapper for Rattle (rattle.exe + rattle_host.dll + std/lib).
.EXAMPLE
    .\rattle-win.ps1 version
    .\rattle-win.ps1 check-hashes
    .\rattle-win.ps1 build hello.rt -Out hello.exe
    .\rattle-win.ps1 build hello.rt -Out hello.exe -Optimize
    .\rattle-win.ps1 build app.rt -Out app.exe -Optimize -Image bin\gpu.dll
    .\rattle-win.ps1 run hello.rt
    .\rattle-win.ps1 ptx kernel.rt -Target sm_75 -Out kernel.ptx
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet('build', 'run', 'ptx', 'check-hashes', 'version', 'help')]
    [string]$Command = 'help',

    [Parameter(Position = 1)]
    [string]$Source = '',

    [string]$Out = '',
    [string]$CrateName = 'app',
    [string]$Image = '',
    [ValidateSet('sm_70', 'sm_75', 'sm_80', 'sm_87', 'sm_90')]
    [string]$Target = 'sm_75',
    [switch]$Optimize
)
$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
$rattleExe = Join-Path $root 'rattle.exe'
$emitPtxExe = Join-Path $root 'emit_ptx.exe'
$hostDll   = Join-Path $root 'rattle_host.dll'
$stdDir    = Join-Path $root 'std'
$libDir    = Join-Path $root 'lib'
$verFile   = Join-Path $root 'VERSION.txt'
$sumFile   = Join-Path $root 'SHA256SUMS'

function Ensure-LibDir {
    $names = @('core', 'os', 'access', 'heap', 'global', 'alloc', 'std')
    $needBase = -not (Test-Path (Join-Path $libDir 'std.rti'))
    $hasBodies = Test-Path (Join-Path $stdDir 'std.bodies')
    $needBodies = $hasBodies -and (-not (Test-Path (Join-Path $libDir 'std.rtb')))
    $hasOpt = Test-Path (Join-Path $stdDir 'std.optimized')
    $needOpt = $hasOpt -and (-not (Test-Path (Join-Path $libDir 'std.rts')))

    if ($needBase -or $needBodies -or $needOpt) {
        New-Item -ItemType Directory -Force $libDir | Out-Null
        foreach ($n in $names) {
            if ($needBase) {
                Copy-Item -Force (Join-Path $stdDir "$n.interface")         (Join-Path $libDir "$n.rti")
                Copy-Item -Force (Join-Path $stdDir "$n.codegen-interface") (Join-Path $libDir "$n.rtc")
                Copy-Item -Force (Join-Path $stdDir "$n.object")            (Join-Path $libDir "$n.rto")
            }
            $bodiesSrc = Join-Path $stdDir "$n.bodies"
            if ($needBodies -and (Test-Path $bodiesSrc)) {
                Copy-Item -Force $bodiesSrc (Join-Path $libDir "$n.rtb")
            }
            $optSrc = Join-Path $stdDir "$n.optimized"
            if ($needOpt -and (Test-Path $optSrc)) {
                Copy-Item -Force $optSrc (Join-Path $libDir "$n.rts")
            }
        }
    }
    return $names
}

switch ($Command) {
    'help' {
        Write-Host "ScAGI / Rattle Windows CLI Wrapper (pure Windows native, zero WSL)"
        Write-Host "  .\rattle-win.ps1 version                                  Show build commit, target, and proof status"
        Write-Host "  .\rattle-win.ps1 check-hashes                             Verify SHA256SUMS of .exe, DLL, std, and lib"
        Write-Host "  .\rattle-win.ps1 build FILE.rt [-Out app.exe] [-Optimize] [-Image foo.dll] Compile a Windows x86-64 executable (--unproved)"
        Write-Host "  .\rattle-win.ps1 run FILE.rt [-Optimize] [-Image foo.dll]                  Compile to temp .exe and run immediately"
        Write-Host "  .\rattle-win.ps1 ptx KERNEL.rt [-Target sm_75] [-Out out.ptx]              Compile Rattle #[kernel] functions to NVIDIA PTX"
        Write-Host ""
        Write-Host "Raw compiler help:"
        & $rattleExe --help | Select-Object -First 20
    }
    'version' {
        if (Test-Path $verFile) {
            Get-Content $verFile
        } else {
            Write-Host "VERSION.txt not found beside rattle.exe"
        }
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $verOut = & $rattleExe --version 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOut) {
                Write-Host "compiler_version=$verOut"
            }
        } finally {
            $ErrorActionPreference = $prevEap
        }
    }
    'check-hashes' {
        if (-not (Test-Path $sumFile)) { throw "SHA256SUMS not found in $root" }
        $ok = 0; $bad = 0
        foreach ($line in Get-Content $sumFile) {
            if (-not $line.Trim()) { continue }
            $parts = $line -split '\s+', 2
            $want = $parts[0].ToLowerInvariant()
            $rel  = $parts[1].Trim()
            $full = Join-Path $root $rel
            if (-not (Test-Path $full)) {
                Write-Host "MISSING: $rel" -ForegroundColor Red
                $bad++
                continue
            }
            $got = (Get-FileHash -Algorithm SHA256 -Path $full).Hash.ToLowerInvariant()
            if ($got -ne $want) {
                Write-Host "MISMATCH: $rel (want $want, got $got)" -ForegroundColor Red
                $bad++
            } else {
                $ok++
            }
        }
        if ($bad -gt 0) { throw "SHA256SUMS check failed ($bad bad, $ok ok)" }
        Write-Host "SHA256SUMS OK: all $ok files verified." -ForegroundColor Green
    }
    'build' {
        if (-not $Source) { throw "Specify a .rt or .rs source file: .\rattle-win.ps1 build hello.rt [-Out hello.exe]" }
        $srcFull = (Resolve-Path $Source).Path
        $outExe  = if ($Out) { $Out } else { [System.IO.Path]::ChangeExtension($srcFull, '.exe') }
        $names   = Ensure-LibDir
        $libsCsv = $names -join ','
        $built   = @($names | ForEach-Object { "$_=$(Join-Path $libDir "$_.rti")" })
        if ($Optimize) {
            if (-not (Test-Path (Join-Path $libDir 'std.rtb'))) {
                throw "-Optimize requires .rtb/.bodies files in std/lib (available in the rattle-f prebuilt bundle: .\tools\fetch-prebuilt.ps1 -Tag rattle-f)."
            }
            $optFlags = @('-O3', '--whole-program')
            $modeNote = '-O3 --whole-program'
        } else {
            $optFlags = @('--baseline')
            $modeNote = '--baseline'
        }
        $imgFlags = @()
        if ($Image) {
            $imgFull = (Resolve-Path $Image).Path
            $imgFlags = @('--image', $imgFull)
        }
        $argList = @('build', '--unproved') + $optFlags + @('--target', 'x86_64-windows') + $imgFlags + @(
            '--library-crates', $libsCsv, '--crate-name', $CrateName, '--output', $outExe) + $built + @("$CrateName=$srcFull,$libsCsv")
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & $rattleExe @argList 2>&1 | ForEach-Object {
                if ($_ -is [System.Management.Automation.ErrorRecord]) {
                    Write-Host $_.ToString()
                } else {
                    Write-Host $_
                }
            }
            $rc = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($rc -ne 0) { exit $rc }
        Write-Host "Built $outExe (x86_64-windows, $modeNote, --unproved preview)"
    }
    'ptx' {
        if (-not $Source) { throw "Specify a .rt kernel source file: .\rattle-win.ps1 ptx kernel.rt [-Target sm_75] [-Out kernel.ptx]" }
        if (-not (Test-Path $emitPtxExe)) { throw "emit_ptx.exe not found beside rattle.exe ($emitPtxExe)" }
        $srcFull = (Resolve-Path $Source).Path
        $outPtx  = if ($Out) { $Out } else { [System.IO.Path]::ChangeExtension($srcFull, '.ptx') }
        $names   = Ensure-LibDir
        $coreBodies = Join-Path $libDir 'core.rtb'
        if (-not (Test-Path $coreBodies)) { throw "core.rtb not found in $libDir (needed for PTX emission)" }
        $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rattle_ptx_" + [guid]::NewGuid().ToString('N').Substring(0, 8))
        New-Item -ItemType Directory -Force $tmpDir | Out-Null
        try {
            $bodiesPath = Join-Path $tmpDir "$CrateName.rtb"
            $coreRti = Join-Path $libDir 'core.rti'
            $coreRtc = Join-Path $libDir 'core.rtc'
            & $rattleExe bodies --target x86_64-windows --library-crates core --crate-name $CrateName --lossy-casts $CrateName `
                --interface $coreRti --codegen-interface $coreRtc --output $bodiesPath $srcFull
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            & $emitPtxExe --target $Target --crate-name $CrateName --output $outPtx $bodiesPath $coreBodies
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            Write-Host "Emitted $outPtx (PTX $Target, unproved)"
        } finally {
            Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
        }
    }
    'run' {
        if (-not $Source) { throw "Specify a .rt or .rs source file: .\rattle-win.ps1 run hello.rt" }
        $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rattle_run_" + [guid]::NewGuid().ToString('N').Substring(0, 8))
        New-Item -ItemType Directory -Force $tmpDir | Out-Null
        $tmpExe = Join-Path $tmpDir "$CrateName.exe"
        try {
            $buildParams = @{ Source = $Source; Out = $tmpExe; CrateName = $CrateName; Optimize = $Optimize }
            if ($Image) {
                $imgFull = (Resolve-Path $Image).Path
                $buildParams['Image'] = $imgFull
                Copy-Item -Force $imgFull (Join-Path $tmpDir (Split-Path -Leaf $imgFull))
            }
            & $PSCommandPath build @buildParams
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            & $tmpExe
            exit $LASTEXITCODE
        } finally {
            Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
        }
    }
}
