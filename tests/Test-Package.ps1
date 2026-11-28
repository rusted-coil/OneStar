[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PackageDir,
    [Parameter(Mandatory = $true)][string]$TestExe,
    [string]$ConverterExe,
    [switch]$Gpu,
    [switch]$FullCpuTest
)

$ErrorActionPreference = 'Stop'
$entries = @(Get-ChildItem -LiteralPath $PackageDir -Force)
$cuda = @($entries | Where-Object { !$_.PSIsContainer -and $_.Name -match '^cudart64_\d+\.dll$' })
if ($cuda.Count -ne 1) { throw 'The release must contain one 64-bit CUDA runtime DLL.' }
$expected = @('data', 'OneStar.exe', 'OneStarCalculatorLib.dll', $cuda[0].Name)
if (Compare-Object $expected @($entries.Name)) { throw "Unexpected package contents: $($entries.Name -join ', ')" }
$directories = @($entries | Where-Object PSIsContainer)
if ($directories.Count -ne 1 -or $directories[0].Name -ne 'data') { throw 'Expected one data directory.' }

$data = @(Get-ChildItem -LiteralPath (Join-Path $PackageDir 'data') -Force)
$requiredData = 'AdditionalDen.json', 'EventDen.json', 'LanguageEn.json', 'LanguageJp.json', 'LanguageZh.json', 'LanguageZh_TW.json'
if (Compare-Object $requiredData $data.Name) { throw 'Packaged data files differ from the release data list.' }
foreach ($file in $data) {
    $source = Join-Path $PSScriptRoot ('..\Data\' + $file.Name)
    if ((Get-FileHash -LiteralPath $source).Hash -ne (Get-FileHash -LiteralPath $file.FullName).Hash) {
        throw "Packaged data differs from $($file.Name)."
    }
}

# Run from a copy so the test runner is never distributed, even when a test fails.
$temp = Get-Item -LiteralPath ([IO.Path]::GetTempPath())
$sandbox = Join-Path $temp.FullName ('OneStar-package-' + [guid]::NewGuid().ToString('N'))
$testDir = New-Item -Path $sandbox -ItemType Directory
try {
    $dataDir = New-Item -Path (Join-Path $sandbox 'data') -ItemType Directory
    foreach ($file in $data) { Copy-Item -LiteralPath $file.FullName -Destination $dataDir.FullName }
    foreach ($file in $entries | Where-Object { !$_.PSIsContainer }) {
        Copy-Item -LiteralPath $file.FullName -Destination $sandbox
    }
    $runner = Join-Path $sandbox 'OneStar.Tests.exe'
    Copy-Item -LiteralPath $TestExe -Destination $runner

    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $runner
    $start.Arguments = '--package'
    if ($Gpu) { $start.Arguments += ' --gpu' }
    if ($FullCpuTest) { $start.Arguments += ' --full-cpu' }
    if ($ConverterExe) { $start.Arguments += ' "' + (Get-Item -LiteralPath $ConverterExe).FullName + '"' }
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.WorkingDirectory = $temp.FullName
    $start.EnvironmentVariables['PATH'] = (Join-Path $env:SystemRoot 'System32')
    if (!$Gpu) { $start.EnvironmentVariables['CUDA_VISIBLE_DEVICES'] = '-1' }
    $process = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        if ($stdout.Result) { Write-Host $stdout.Result.TrimEnd() }
        if ($stderr.Result) { Write-Host $stderr.Result.TrimEnd() }
        if ($process.ExitCode -ne 0) { throw "Packaged application regression tests failed ($($process.ExitCode))." }
    } finally { $process.Dispose() }
} finally {
    if ($testDir.Parent.FullName.TrimEnd('\') -ne $temp.FullName.TrimEnd('\') -or $testDir.Name -notmatch '^OneStar-package-[0-9a-f]{32}$') {
        throw "Unexpected temporary test directory: $sandbox"
    }
    Remove-Item -LiteralPath $testDir.FullName -Recurse -Force
}
