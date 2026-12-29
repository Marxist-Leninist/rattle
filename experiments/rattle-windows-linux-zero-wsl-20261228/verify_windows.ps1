param(
    [Parameter(Mandatory = $true)]
    [string]$RattleDir,
    [string]$OutDir = "$env:TEMP\rattle-win-verify"
)

$ErrorActionPreference = 'Stop'
$rattleWin = Join-Path $RattleDir 'rattle-win.ps1'
$rattleExe = Join-Path $RattleDir 'rattle.exe'
$libDir    = Join-Path $RattleDir 'lib'
$here = $PSScriptRoot

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "[1/4] Verifying SHA256SUMS in $RattleDir ..."
$global:LASTEXITCODE = 0
& $rattleWin check-hashes
if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "check-hashes failed with exit $LASTEXITCODE" }

Write-Host "[2/4] Building and running hello_win.rt (native Windows, --unproved preview) ..."
$helloExe = Join-Path $OutDir 'hello_win.exe'
$global:LASTEXITCODE = 0
& $rattleWin build (Join-Path $here 'hello_win.rt') -Out $helloExe
if ($LASTEXITCODE -ne 0) { throw "hello_win build failed (exit=$LASTEXITCODE)" }
$helloOut = & $helloExe
if ($LASTEXITCODE -ne 0 -or ($helloOut -join "`n") -notmatch 'Hello from native Windows Rattle on MSI!') {
    throw "hello_win unexpected output: $helloOut (exit=$LASTEXITCODE)"
}
Write-Host "  OK: $helloOut"

Write-Host "[3/4] Building and running fib_vec_win.rt (recursion + Vec heap allocation) ..."
$fibExe = Join-Path $OutDir 'fib_vec_win.exe'
$global:LASTEXITCODE = 0
& $rattleWin build (Join-Path $here 'fib_vec_win.rt') -Out $fibExe
if ($LASTEXITCODE -ne 0) { throw "fib_vec_win build failed (exit=$LASTEXITCODE)" }
$fibOut = & $fibExe
if ($LASTEXITCODE -ne 0 -or ($fibOut -join "`n") -notmatch 'fib\(20\)=6765, vec_sum=4950') {
    throw "fib_vec_win unexpected output: $fibOut (exit=$LASTEXITCODE)"
}
Write-Host "  OK: $fibOut"

Write-Host "[4/4] Verifying x86_64-windows refuses builds without --unproved ..."
$refusedExe = Join-Path $OutDir 'refused.exe'
if (Test-Path $refusedExe) { Remove-Item -Force $refusedExe }
$names = @('core', 'os', 'access', 'heap', 'global', 'alloc', 'std')
$libsCsv = $names -join ','
$built = @($names | ForEach-Object { "$_=$(Join-Path $libDir "$_.rti")" })
$srcHello = (Resolve-Path (Join-Path $here 'hello_win.rt')).Path
$refuseArgs = @('build', '--baseline', '--target', 'x86_64-windows',
    '--library-crates', $libsCsv, '--crate-name', 'app', '--output', $refusedExe) + $built + @("app=$srcHello,$libsCsv")
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$refusedOut = & $rattleExe @refuseArgs 2>&1
$refusedCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap
$refusedText = ($refusedOut | ForEach-Object { $_.ToString() }) -join ' '
if ($refusedCode -eq 0 -or (Test-Path $refusedExe) -or $refusedText -notmatch 'needs --unproved') {
    throw "Expected 'needs --unproved' refusal, got exit=$refusedCode output=$refusedText"
}
Write-Host "  OK: refused cleanly (exit=$refusedCode): $refusedText"
Write-Host "ALL WINDOWS VERIFICATION CHECKS PASSED (ZERO WSL)."
