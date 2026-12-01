#!/usr/bin/env python3
# Copyright (c) 2026 MekaHime Inc.
# SPDX-License-Identifier: MIT
"""Build her desktop pet window for macOS: pet-macos/ (Swift, AppKit + WebKit) into envs/pet/OpenAmika.app.

    envs/brain/bin/python scripts/build_pet_macos.py

Needs the Xcode Command Line Tools (xcode-select --install; full Xcode is not needed). The app is signed ad hoc on this
Mac: macOS asks once whether it may use the microphone, and asks again after a rebuild, because the signature is new.
The Use page's "Install and open" runs this script too (speech/pet_window.py). Exit code 0 when the app is built.
"""
from __future__ import annotations

import hashlib
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'pet-macos'
OUT = ROOT / 'envs' / 'pet'
APP = OUT / 'OpenAmika.app'                       # pet.py HOST_APP, speech/pet_window.py HOST_APP
SCRATCH = OUT / 'build'
STAMP = OUT / 'openamika-source.sha256'           # the sources APP was built from (setup_core.py ensure_pet_window)


def source_digest(source: Path = SOURCE) -> str:
    """SHA-256 over the files of pet-macos/ (names and contents; hidden ones such as .DS_Store or a .build folder left
    out): a rebuild is due when it differs from STAMP."""
    digest = hashlib.sha256()
    for path in sorted(p for p in source.rglob('*') if p.is_file()):
        if any(part.startswith('.') for part in path.relative_to(source).parts):
            continue
        digest.update(path.relative_to(source).as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def run(command: list) -> None:
    print('$ ' + ' '.join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True, stdin=subprocess.DEVNULL)


def main() -> int:
    if sys.platform != 'darwin':
        print('ERROR: her native desktop window is built on macOS only (Windows uses pywebview).')
        return 1
    swift = shutil.which('swift')
    if not swift:
        print('ERROR: swift was not found: install the Xcode Command Line Tools first (xcode-select --install).')
        return 1
    try:
        run([swift, 'build', '-c', 'release', '--package-path', SOURCE, '--scratch-path', SCRATCH])
        binary = Path(subprocess.run([swift, 'build', '-c', 'release', '--package-path', str(SOURCE),
                                      '--scratch-path', str(SCRATCH), '--show-bin-path'], check=True,
                                     capture_output=True, text=True).stdout.strip()) / 'OpenAmikaPet'
        info = plistlib.loads((SOURCE / 'Info.plist').read_bytes())
        staging = OUT / (APP.name + '.new')
        shutil.rmtree(staging, ignore_errors=True)
        (staging / 'Contents' / 'MacOS').mkdir(parents=True)
        shutil.copy2(binary, staging / 'Contents' / 'MacOS' / info['CFBundleExecutable'])
        (staging / 'Contents' / 'Info.plist').write_bytes(plistlib.dumps(info))
        run(['codesign', '--force', '--sign', '-', '--timestamp=none', staging])
        shutil.rmtree(APP, ignore_errors=True)
        staging.rename(APP)
        STAMP.write_text(source_digest() + '\n', 'ascii')
    except (OSError, subprocess.CalledProcessError) as error:
        print(f'ERROR: her desktop window could not be built: {error}')
        return 1
    print(f'OK her desktop window: {APP}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
