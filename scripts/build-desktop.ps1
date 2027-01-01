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
$editionFilePath = Join-Path $projectRoot 'backend\app\desktop\_build_edition.py'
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

function Write-EditionModule {
    param([bool]$ForceFairPlay)
    $pyBool = if ($ForceFairPlay) { 'True' } else { 'False' }
    $content = @"
"""Compile-time desktop edition contract.

``scripts/build-desktop.ps1`` sets ``FORCE_FAIR_PLAY_EDITION = True`` while building
``duckchessanti`` so Fair-Play enforcement is compiled directly into frozen PYZ
bytecode and cannot be bypassed by renaming the executable or setting
environment variables.
"""

from __future__ import annotations

FORCE_FAIR_PLAY_EDITION: bool = $pyBool
"@
    [System.IO.File]::WriteAllText($editionFilePath, $content, (New-Object System.Text.UTF8Encoding($false)))
}

function Write-DesktopSpec {
    param(
        [string]$AppName,
        [string]$SpecFilePath
    )
    $entryPy = $entryPath.Replace('\', '/')
    $backendPy = $backendPath.Replace('\', '/')
    $sfBinPy = $stockfishBinary.FullName.Replace('\', '/')
    $sfCopyPy = (Join-Path $stockfishRoot 'Copying.txt').Replace('\', '/')
    $sfAuthPy = (Join-Path $stockfishRoot 'AUTHORS').Replace('\', '/')
    $sfSrcPy = (Join-Path $stockfishRoot 'src').Replace('\', '/')
    $logoPy = $logoAssetPath.Replace('\', '/')
    $atlasPy = $themeAtlasPath.Replace('\', '/')
    $iconPy = $iconPath.Replace('\', '/')

    $specContent = @"
# -*- mode: python ; coding: utf-8 -*-

a = Analysis(
    ['$entryPy'],
    pathex=['$backendPy'],
    binaries=[('$sfBinPy', 'tools/stockfish')],
    datas=[
        ('$sfCopyPy', 'licenses/stockfish'),
        ('$sfAuthPy', 'licenses/stockfish'),
        ('$sfSrcPy', 'stockfish-source'),
        ('$logoPy', 'app/desktop/assets'),
        ('$atlasPy', 'app/vision/assets'),
    ],
    hiddenimports=['app.desktop._build_edition'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'setuptools',
        'pkg_resources',
        'pytest',
        '_pytest',
        'unittest',
        'doctest',
        'pdb',
        'tkinter',
        'numpy.tests',
        'numpy._pyinstaller',
        'numpy.f2py.tests',
        'numpy.typing.tests',
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='$AppName',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=True,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['$iconPy'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='$AppName',
)
"@
    [System.IO.File]::WriteAllText($SpecFilePath, $specContent, (New-Object System.Text.UTF8Encoding($false)))
}

function Sync-BundleRuntimeAndDocs {
    param([string]$OutputDir)
    $environmentRoot = Split-Path -Parent (Split-Path -Parent $pythonPath)
    $pysideRuntime = Join-Path $environmentRoot 'Lib\site-packages\PySide6'
    $internalRuntime = Join-Path $OutputDir '_internal'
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
    Copy-Item -LiteralPath (Join-Path $projectRoot 'README.md') -Destination $OutputDir -Force
    Copy-Item -LiteralPath (Join-Path $projectRoot 'THIRD_PARTY_NOTICES.md') -Destination $OutputDir -Force
}

$editions = @(
    @{ Name = 'duckchess'; ForceFairPlay = $false },
    @{ Name = 'duckchessanti'; ForceFairPlay = $true }
)

try {
    foreach ($ed in $editions) {
        $appName = $ed.Name
        $forceFp = [bool]$ed.ForceFairPlay
        $edWorkPath = Join-Path $workPath $appName
        $edSpecFile = Join-Path $specPath "$appName.spec"
        New-Item -ItemType Directory -Force -Path $edWorkPath | Out-Null

        # Remove stale pyc for _build_edition so PyInstaller compiles fresh constant
        $editionPycDir = Join-Path $projectRoot 'backend\app\desktop\__pycache__'
        if (Test-Path -LiteralPath $editionPycDir) {
            Get-ChildItem -LiteralPath $editionPycDir -Filter '_build_edition*.pyc' -File -ErrorAction SilentlyContinue | Remove-Item -Force
        }

        Write-EditionModule -ForceFairPlay $forceFp
        Write-DesktopSpec -AppName $appName -SpecFilePath $edSpecFile

        Write-Host "Building $appName Desktop (FORCE_FAIR_PLAY_EDITION=$forceFp)..."
        & $pythonPath -m PyInstaller --noconfirm --clean --distpath $distPath --workpath $edWorkPath $edSpecFile
        if ($LASTEXITCODE -ne 0) {
            throw "PyInstaller build failed for $appName."
        }

        $outputDir = Join-Path $distPath $appName
        Sync-BundleRuntimeAndDocs -OutputDir $outputDir
        Write-Host "Desktop build ready: $(Join-Path $outputDir "$appName.exe")"
    }
} finally {
    Write-EditionModule -ForceFairPlay $false
    $editionPycDir = Join-Path $projectRoot 'backend\app\desktop\__pycache__'
    if (Test-Path -LiteralPath $editionPycDir) {
        Get-ChildItem -LiteralPath $editionPycDir -Filter '_build_edition*.pyc' -File -ErrorAction SilentlyContinue | Remove-Item -Force
    }
}
