# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules

hiddenimports = ['models', 'utils', 'video_pipeline']
hiddenimports += collect_submodules('models')
hiddenimports += collect_submodules('utils')


a = Analysis(
    ['ui_inference.py'],
    pathex=['C:\\Users\\WQC8G44\\Downloads\\ultrasound_quality_correction_v3\\ultrasound_quality_correction'],
    binaries=[],
    datas=[('packaging/windows/app_icon.png', 'packaging/windows')],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='UltrasoundQC',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    version='packaging\\windows\\version_info.txt',
    icon=['packaging\\windows\\app_icon.ico'],
)
