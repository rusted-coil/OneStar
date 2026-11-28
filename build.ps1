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

$publish = $useCuda -and $Configuration -eq 'Release'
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
    $testExe = Join-Path $output 'OneStar.Tests.exe'
    $converterExe = Join-Path $PSScriptRoot "DenListConverter\bin\$Configuration\DenListConverter.exe"
    if (!$publish) {
        $options = @($converterExe)
        if ($GpuTest) { $options += '--gpu' }
        if ($FullCpuTest) { $options += '--full-cpu' }
        & $testExe @options
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
if (!$publish) { return }

# Read the import table so a DLL left by another Toolkit is never selected for release.
$toolsVersion = (Get-Content -LiteralPath (Join-Path $installation 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt') -Raw).Trim()
$dumpbin = Join-Path $installation "VC\Tools\MSVC\$toolsVersion\bin\Hostx64\x64\dumpbin.exe"
$imports = & $dumpbin /nologo /dependents (Join-Path $output 'OneStarCalculatorLib.dll')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$cudaDll = @($imports | ForEach-Object { if ($_.Trim() -match '^cudart64_\d+\.dll$') { $_.Trim() } })
if ($cudaDll.Count -ne 1) { throw 'Expected exactly one shared x64 CUDA runtime in OneStarCalculatorLib.dll.' }

$package = Join-Path $PSScriptRoot 'build'
$scratchRoot = Get-Item -LiteralPath (Join-Path $PSScriptRoot 'OneStar\obj')
if (($scratchRoot.Attributes -bor $scratchRoot.Parent.Attributes) -band [IO.FileAttributes]::ReparsePoint) {
    throw "Expected local build directories inside $PSScriptRoot."
}
$work = Join-Path $scratchRoot.FullName ('publish-' + [guid]::NewGuid().ToString('N'))
$stage = Join-Path $work 'new'
$previous = Join-Path $work 'previous'
$dataFiles = 'AdditionalDen.json', 'EventDen.json', 'LanguageEn.json', 'LanguageJp.json', 'LanguageZh.json', 'LanguageZh_TW.json'
[IO.Directory]::CreateDirectory((Join-Path $stage 'data')) | Out-Null
try {
    foreach ($name in @('OneStar.exe', 'OneStarCalculatorLib.dll', $cudaDll[0])) {
        Copy-Item -LiteralPath (Join-Path $output $name) -Destination $stage
    }
    foreach ($name in $dataFiles) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot "Data\$name") -Destination (Join-Path $stage 'data')
    }
    if ($Test -or $GpuTest -or $FullCpuTest) {
        & (Join-Path $PSScriptRoot 'tests\Test-Package.ps1') -PackageDir $stage -TestExe $testExe -ConverterExe $converterExe -Gpu:$GpuTest -FullCpuTest:$FullCpuTest
    }

    # Swap complete directories. Keep any user-created files (e.g. list.txt) in the backup.
    if (Test-Path -LiteralPath $package) {
        $old = Get-Item -LiteralPath $package -Force
        if (!$old.PSIsContainer -or ($old.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Expected a local output directory at $package."
        }
        [IO.Directory]::Move($package, $previous)
    }
    try { [IO.Directory]::Move($stage, $package) }
    catch {
        if ([IO.Directory]::Exists($previous)) { [IO.Directory]::Move($previous, $package) }
        throw
    }
    if ([IO.Directory]::Exists($previous)) {
        $extra = @(foreach ($entry in Get-ChildItem -LiteralPath $previous -Force) {
            if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { $entry }
            elseif ($entry.PSIsContainer -and $entry.Name -eq 'data') {
                Get-ChildItem -LiteralPath $entry.FullName -Force | Where-Object {
                    $_.PSIsContainer -or ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $_.Name -notin $dataFiles
                }
            }
            elseif ($entry.PSIsContainer -or ($entry.Name -notin 'OneStar.exe', 'OneStarCalculatorLib.dll' -and $entry.Name -notmatch '^cudart64_\d+\.dll$')) { $entry }
        })
        if ($extra.Count) { Write-Host "Preserved previous output with additional files in $previous" }
        else {
            try { Remove-Item -LiteralPath $previous -Recurse -Force }
            catch { Write-Warning "Could not remove previous output at $previous. $($_.Exception.Message)" }
        }
    }
    Write-Host "Distribution ready: $package"
}
finally {
    if ([IO.Directory]::Exists($stage)) { Remove-Item -LiteralPath $stage -Recurse -Force }
    if (![IO.Directory]::Exists($previous)) { [IO.Directory]::Delete($work) }
}
