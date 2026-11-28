[CmdletBinding()]
param(
    [ValidateSet('Release', 'Debug')][string]$Configuration = 'Release',
    [ValidateSet('x64', 'x86')][string]$Platform = 'x64',
    [switch]$CpuOnly,
    [switch]$Test,
    [switch]$GpuTest,
    [switch]$FullCpuTest,
    [ValidatePattern('^\d+\.\d+$')][string]$CudaVersion
)

$ErrorActionPreference = 'Stop'
$useCuda = $Platform -eq 'x64' -and !$CpuOnly
if (!$useCuda -and $CudaVersion) {
    throw 'CUDA options require an x64 GPU build.'
}
if ($GpuTest -and !$useCuda) { throw '-GpuTest requires an x64 CUDA build.' }

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (!(Test-Path -LiteralPath $vswhere)) { throw 'Install Visual Studio with Desktop development with C++ and MSBuild.' }
$installations = & $vswhere -all -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$msbuild = $null
foreach ($installation in $installations) {
    $candidate = Join-Path $installation 'MSBuild\Current\Bin\amd64\MSBuild.exe'
    if (!(Test-Path -LiteralPath $candidate)) { continue }
    if ($useCuda) {
        # Use the integrations installed for this Visual Studio and its matching Toolkit.
        $vsMajor = (Get-Item -LiteralPath $candidate).VersionInfo.ProductMajorPart
        $vcRoot = Join-Path $installation "MSBuild\Microsoft\VC\v${vsMajor}0\BuildCustomizations"
        $versions = Get-ChildItem -LiteralPath $vcRoot -Filter 'CUDA *.props' -ErrorAction SilentlyContinue |
            ForEach-Object { if ($_.BaseName -match '^CUDA (\d+\.\d+)$') { [version]$Matches[1] } } |
            Sort-Object -Descending -Unique
        $toolkit = $null
        foreach ($version in $versions) {
            if ($CudaVersion -and $CudaVersion -ne "$version") { continue }
            $toolkit = [Environment]::GetEnvironmentVariable("CUDA_PATH_V$($version.Major)_$($version.Minor)")
            if (!$toolkit) { $toolkit = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA\v$version" }
            if (Test-Path -LiteralPath (Join-Path $toolkit 'bin\nvcc.exe')) { break }
            $toolkit = $null
        }
        if (!$toolkit) { continue }
    }
    $msbuild = $candidate
    break
}
if (!$msbuild) {
    throw 'Compatible MSBuild/VC tools were not found. For a GPU build install the CUDA Toolkit with Visual Studio integration, or run .\build.ps1 -CpuOnly.'
}

$arguments = @((Join-Path $PSScriptRoot 'OneStar.sln'), '/restore', '/nologo', '/m:1', '/v:minimal',
    "/p:Configuration=$Configuration", "/p:Platform=$Platform", '/p:RestorePackagesConfig=true',
    '/p:UseSharedCompilation=false', '/p:GenerateResourceMSBuildArchitecture=CurrentArchitecture',
    '/p:GenerateResourceMSBuildRuntime=CurrentRuntime', "/p:OneStarUseCuda=$($useCuda.ToString().ToLowerInvariant())")
if ($useCuda) {
    Write-Host "CUDA $version ($toolkit)"
    $arguments += "/p:OneStarCudaVersion=$version", "/p:CudaToolkitCustomDir=$toolkit"
}
Write-Host "MSBuild $msbuild"
& $msbuild @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$outputPlatform = if ($Platform -eq 'x64' -and !$useCuda) { 'x64-cpu' } else { $Platform }
$output = Join-Path $PSScriptRoot "OneStar\bin\$Configuration\$outputPlatform"
Write-Host "Built $(Join-Path $output 'OneStar.exe')"

if ($Test -or $GpuTest -or $FullCpuTest) {
    $testArgs = @('/nologo', '/m:1', '/v:minimal', "/p:Configuration=$Configuration",
        "/p:ProductOutput=$output", '/p:UseSharedCompilation=false')
    $nativePlatform = if ($Platform -eq 'x86') { 'Win32' } else { 'x64' }
    & $msbuild (Join-Path $PSScriptRoot 'tests\CpuRegression.vcxproj') @testArgs "/p:Platform=$nativePlatform"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & (Join-Path $output 'CpuRegression.exe')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $msbuild (Join-Path $PSScriptRoot 'tests\OneStar.Tests.csproj') @testArgs "/p:Platform=$Platform"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $options = @((Join-Path $PSScriptRoot "DenListConverter\bin\$Configuration\DenListConverter.exe"))
    if ($GpuTest) { $options += '--gpu' }
    if ($FullCpuTest) { $options += '--full-cpu' }
    & (Join-Path $output 'OneStar.Tests.exe') @options
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
