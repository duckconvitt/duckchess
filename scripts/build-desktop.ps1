$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$packagePythonPath = Join-Path $projectRoot '.venv-package\Scripts\python.exe'
$pythonPath = if (Test-Path -LiteralPath $packagePythonPath) {
    $packagePythonPath
} else {
    Join-Path $projectRoot '.venv\Scripts\python.exe'
}
$distPath = Join-Path $projectRoot 'dist'
$workPath = Join-Path $projectRoot 'build\pyinstaller'
$specPath = Join-Path $projectRoot 'build'
$entryPath = Join-Path $projectRoot 'backend\app\desktop\__main__.py'
$backendPath = Join-Path $projectRoot 'backend'
$stockfishRoot = Join-Path $projectRoot 'tools\stockfish\stockfish'
$stockfishBinary = Get-ChildItem -LiteralPath $stockfishRoot -Filter 'stockfish*.exe' -File | Select-Object -First 1

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Virtual environment not found. Run .\scripts\setup.ps1 first.'
}
if (-not $stockfishBinary) {
    & (Join-Path $PSScriptRoot 'install-stockfish.ps1')
    $stockfishBinary = Get-ChildItem -LiteralPath $stockfishRoot -Filter 'stockfish*.exe' -File | Select-Object -First 1
}
if (-not $stockfishBinary) {
    throw 'Stockfish executable was not found.'
}

foreach ($target in @($distPath, $workPath)) {
    $resolvedParent = [System.IO.Path]::GetFullPath((Split-Path -Parent $target))
    if (-not $resolvedParent.StartsWith($projectRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to clean a path outside the project: $target"
    }
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Recurse -Force
    }
}
New-Item -ItemType Directory -Force -Path $distPath, $workPath, $specPath | Out-Null

$iconPath = Join-Path $projectRoot 'duckchess.ico'
$logoAssetPath = Join-Path $projectRoot 'backend\app\desktop\assets\duckchess-logo.png'
$themeAtlasPath = Join-Path $projectRoot 'backend\app\vision\assets\builtin_themes.npz'
if (-not (Test-Path -LiteralPath $themeAtlasPath)) {
    throw "Built-in theme atlas not found at $themeAtlasPath. Run scripts\build_theme_atlas.py first."
}
$arguments = @(
    '-m', 'PyInstaller',
    '--noconfirm',
    '--clean',
    '--windowed',
    '--onedir',
    '--name', 'duckchess',
    '--icon', $iconPath,
    '--distpath', $distPath,
    '--workpath', $workPath,
    '--specpath', $specPath,
    '--paths', $backendPath,
    '--add-binary', "$($stockfishBinary.FullName);tools\stockfish",
    '--add-data', "$(Join-Path $stockfishRoot 'Copying.txt');licenses\stockfish",
    '--add-data', "$(Join-Path $stockfishRoot 'AUTHORS');licenses\stockfish",
    '--add-data', "$(Join-Path $stockfishRoot 'src');stockfish-source",
    '--add-data', "$logoAssetPath;app\desktop\assets",
    '--add-data', "$themeAtlasPath;app\vision\assets",
    $entryPath
)

Write-Host 'Building duckchess Desktop...'
& $pythonPath @arguments
if ($LASTEXITCODE -ne 0) {
    throw 'PyInstaller build failed.'
}

$output = Join-Path $distPath 'duckchess'
$environmentRoot = Split-Path -Parent (Split-Path -Parent $pythonPath)
$pysideRuntime = Join-Path $environmentRoot 'Lib\site-packages\PySide6'
$internalRuntime = Join-Path $output '_internal'
# PySide6 6.12 is built with a newer MSVC runtime than Python 3.14 currently
# bundles. Windows searches _internal before _internal\PySide6, so leaving the
# older root DLLs there makes QtCore fail with "procedure could not be found".
# Put the matching PySide6 runtime at the first search location.
foreach ($pattern in @('msvcp140*.dll', 'vcruntime140*.dll')) {
    Get-ChildItem -LiteralPath $pysideRuntime -Filter $pattern -File | ForEach-Object {
        $destination = Join-Path $internalRuntime $_.Name
        $sourceVersion = [version]$_.VersionInfo.FileVersion
        $destinationVersion = if (Test-Path -LiteralPath $destination) {
            [version](Get-Item -LiteralPath $destination).VersionInfo.FileVersion
        } else {
            [version]'0.0.0.0'
        }
        if ($sourceVersion -gt $destinationVersion) {
            Copy-Item -LiteralPath $_.FullName -Destination $destination -Force
        }
    }
}
Copy-Item -LiteralPath (Join-Path $projectRoot 'README.md') -Destination $output
Copy-Item -LiteralPath (Join-Path $projectRoot 'THIRD_PARTY_NOTICES.md') -Destination $output
Write-Host "Desktop build ready: $(Join-Path $output 'duckchess.exe')"

