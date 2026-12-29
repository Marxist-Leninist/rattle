param(
    [string]$RattleRoot = $env:RATTLE_ROOT,
    [string]$Vcvars = $env:VCVARS64_BAT
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $RattleRoot) {
    $rattleCmd = Get-Command rattle.exe -ErrorAction SilentlyContinue
    if ($rattleCmd) {
        $RattleRoot = Split-Path -Parent $rattleCmd.Source
    }
}
if (-not $RattleRoot -or -not (Test-Path (Join-Path $RattleRoot 'rattle.exe'))) {
    throw "Set -RattleRoot or `$env:RATTLE_ROOT to a directory containing rattle.exe and std\*.rti (e.g. a Rattle Windows release package)."
}
$StdDir = Join-Path $RattleRoot 'std'
if (-not (Test-Path (Join-Path $StdDir 'std.rti'))) {
    throw "Standard library interfaces not found under $StdDir"
}

if (-not $Vcvars) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vsInstall) {
            $candidate = Join-Path $vsInstall 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path $candidate) { $Vcvars = $candidate }
        }
    }
}
if (-not $Vcvars) {
    $fallbacks = @(
        'C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
    )
    foreach ($cand in $fallbacks) {
        if (Test-Path $cand) { $Vcvars = $cand; break }
    }
}
if (-not $Vcvars -or -not (Test-Path $Vcvars)) {
    throw "vcvars64.bat not found. Pass -Vcvars or set `$env:VCVARS64_BAT to your MSVC 64-bit environment script."
}

New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot 'bin') | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot 'checkpoints') | Out-Null

$GpuC = Join-Path $ProjectRoot 'gpu\rattle_lm_gpu.c'
$GpuObj = Join-Path $ProjectRoot 'gpu\rattle_lm_gpu.obj'
$GpuDll = Join-Path $ProjectRoot 'gpu\rattle_lm_gpu.dll'
$BinDll = Join-Path $ProjectRoot 'bin\rattle_lm_gpu.dll'
$MainRt = Join-Path $ProjectRoot 'src\main.rt'
$OutExe = Join-Path $ProjectRoot 'bin\rattle_lm.exe'

Write-Host '[1/2] Building GPU v2 DLL (nvcuda.dll + SM 7.5 PTX + CUDA Graphs + Tensor Cores) with MSVC...'
$clCmd = "call `"$Vcvars`" >nul && cl /nologo /LD /O2 /W3 /Fe:`"$GpuDll`" /Fo:`"$GpuObj`" `"$GpuC`" && copy /Y `"$GpuDll`" `"$BinDll`" >nul"
cmd /c $clCmd
if ($LASTEXITCODE -ne 0) {
    throw "MSVC DLL build failed with exit code $LASTEXITCODE"
}

Write-Host '[2/2] Building Rattle executable (-O3, x86_64-windows, --unproved, --image rattle_lm_gpu.dll)...'
& (Join-Path $RattleRoot 'rattle.exe') build --unproved -O3 --target x86_64-windows `
    --image $BinDll `
    --library-crates core,os,access,heap,global,alloc,std `
    --crate-name app `
    --output $OutExe `
    "core=$StdDir\core.rti" `
    "os=$StdDir\os.rti" `
    "access=$StdDir\access.rti" `
    "heap=$StdDir\heap.rti" `
    "global=$StdDir\global.rti" `
    "alloc=$StdDir\alloc.rti" `
    "std=$StdDir\std.rti" `
    "app=$MainRt,core,os,access,heap,global,alloc,std"

if ($LASTEXITCODE -ne 0) {
    throw "Rattle build failed with exit code $LASTEXITCODE"
}

Write-Host "Build succeeded: $OutExe (with $BinDll)"
