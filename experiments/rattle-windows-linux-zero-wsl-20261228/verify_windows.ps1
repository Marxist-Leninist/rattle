param(
    [Parameter(Mandatory = $true)]
    [string]$RattleDir,
    [string]$OutDir = "$env:TEMP\rattle-win-verify"
)

$ErrorActionPreference = 'Stop'
$rattleWin = Join-Path $RattleDir 'rattle-win.ps1'
$rattleExe = Join-Path $RattleDir 'rattle.exe'
$here = $PSScriptRoot

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "[1/4] Verifying SHA256SUMS in $RattleDir ..."
& $rattleWin check-hashes
if ($LASTEXITCODE -ne 0) { throw "check-hashes failed with exit $LASTEXITCODE" }

Write-Host "[2/4] Building and running hello_win.rt (native Windows, --unproved preview) ..."
$helloExe = Join-Path $OutDir 'hello_win.exe'
& $rattleWin build (Join-Path $here 'hello_win.rt') -o $helloExe
if ($LASTEXITCODE -ne 0) { throw "hello_win build failed" }
$helloOut = & $helloExe
if ($LASTEXITCODE -ne 0 -or $helloOut -notmatch 'Hello from native Windows Rattle on MSI!') {
    throw "hello_win unexpected output: $helloOut (exit=$LASTEXITCODE)"
}
Write-Host "  OK: $helloOut"

Write-Host "[3/4] Building and running fib_vec_win.rt (recursion + Vec heap allocation) ..."
$fibExe = Join-Path $OutDir 'fib_vec_win.exe'
& $rattleWin build (Join-Path $here 'fib_vec_win.rt') -o $fibExe
if ($LASTEXITCODE -ne 0) { throw "fib_vec_win build failed" }
$fibOut = & $fibExe
if ($LASTEXITCODE -ne 0 -or $fibOut -notmatch 'fib\(20\)=6765, vec_sum=4950') {
    throw "fib_vec_win unexpected output: $fibOut (exit=$LASTEXITCODE)"
}
Write-Host "  OK: $fibOut"

Write-Host "[4/4] Verifying x86_64-windows refuses builds without --unproved ..."
$refusedExe = Join-Path $OutDir 'refused.exe'
if (Test-Path $refusedExe) { Remove-Item -Force $refusedExe }
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$refusedOut = & $rattleExe executable --target x86_64-windows --baseline (Join-Path $here 'hello_win.rt') -o $refusedExe 2>&1
$refusedCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($refusedCode -eq 0 -or (Test-Path $refusedExe)) {
    throw "Expected refusal without --unproved, got exit=$refusedCode"
}
Write-Host "  OK: refused cleanly (exit=$refusedCode): $($refusedOut -join ' ')"
Write-Host "ALL WINDOWS VERIFICATION CHECKS PASSED (ZERO WSL)."
