# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for Drum Sample Extractor.
Builds a standalone executable for distribution.

Usage:
    pyinstaller build.spec
"""

import sys
import os

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[
        'drum_extractor',
        'drum_extractor.processing',
        'drum_extractor.processing.separator',
        'drum_extractor.processing.onset_detector',
        'drum_extractor.processing.classifier',
        'drum_extractor.processing.audio_processor',
        'drum_extractor.processing.exporter',
        'drum_extractor.processing.pipeline',
        'drum_extractor.gui',
        'drum_extractor.gui.app',
        'drum_extractor.gui.waveform_view',
        'drum_extractor.gui.sample_list',
        'customtkinter',
        'librosa',
        'soundfile',
        'scipy',
        'numpy',
        'matplotlib',
        'matplotlib.backends.backend_tkagg',
        'PIL',
        'pygame',
        'demucs',
        'demucs.api',
        'torch',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='DrumSampleExtractor',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # No console window on Windows
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='DrumSampleExtractor',
)
