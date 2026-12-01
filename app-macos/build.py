#!/usr/bin/env python3
# Copyright (c) 2026 MekaHime Inc.
# SPDX-License-Identifier: MIT
"""Build OpenAmika.app for macOS from app-macos/ (Swift: AppKit, WebKit, ServiceManagement) into envs/app/.

    python3 app-macos/build.py                    the app, signed ad hoc (for this Mac)
    python3 app-macos/build.py --sign "Developer ID Application: Your Name (TEAMID)"
                                                  signed with your identity (or OPENAMIKA_SIGN_IDENTITY)
    python3 app-macos/build.py --sign "Developer ID Application: …" --keychain-profile openamika-notary
                                                  signed, then notarized and stapled (or OPENAMIKA_NOTARY_PROFILE)
    python3 app-macos/build.py --test             the app's own tests (swift test), nothing built

Needs the Xcode Command Line Tools (xcode-select --install; full Xcode is not needed). The app is one bundle,
org.openamika.app, with the hardened runtime and the entitlements in app-macos/OpenAmika.entitlements (microphone,
camera). It carries no Python, no model and none of her voice or Live2D files: it runs the OpenAmika folder it was
built from (OpenAmikaInstallFolder in its Info.plist; the app can be pointed at another folder). Notarization needs a
notarytool keychain profile, made once in your own terminal (this script never asks for, prints or stores an Apple
credential):

    xcrun notarytool store-credentials openamika-notary --apple-id <your Apple ID> --team-id <TEAMID>

Without a profile, or with the ad-hoc signature, the notarization step is skipped and says so. The ad-hoc signature
changes with every build, so macOS asks again for the microphone after a rebuild; a Developer ID signature keeps the
answer. pet.py hands her desktop pet window over to this app's executable (`OpenAmika pet …`), and the Use page's
"Install and open" runs this script. Exit code 0 when the app is built (and, when asked, notarized).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
OUT = ROOT / 'envs' / 'app'
APP_NAME = 'OpenAmika.app'                        # pet.py HOST_APP, speech/pet_window.py HOST_APP, launch.py
STAMP_NAME = 'openamika-source.sha256'            # the sources the app was built from (setup_core.py ensure_mac_app)
ENTITLEMENTS = SOURCE / 'OpenAmika.entitlements'
AD_HOC = '-'


def source_digest(source: Path = SOURCE) -> str:
    """SHA-256 over the files of app-macos/ (names and contents; hidden ones such as .DS_Store or the .build folder
    left out): a rebuild is due when it differs from the stamp next to the app."""
    digest = hashlib.sha256()
    for path in sorted(p for p in source.rglob('*') if p.is_file()):
        relative = path.relative_to(source)
        if any(part.startswith('.') or part == '__pycache__' for part in relative.parts):
            continue
        digest.update(relative.as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def run(command: list, **kwargs) -> subprocess.CompletedProcess:
    print('$ ' + ' '.join(str(part) for part in command), flush=True)
    return subprocess.run([str(part) for part in command], check=True, stdin=subprocess.DEVNULL, **kwargs)


def testing_flags(swift: str) -> list:
    """The Command Line Tools ship Swift Testing without telling the compiler where its macros are."""
    plugins = Path(os.path.realpath(swift)).parent.parent / 'lib' / 'swift' / 'host' / 'plugins' / 'testing'
    return ['-Xswiftc', '-plugin-path', '-Xswiftc', str(plugins)] if plugins.is_dir() else []


def version() -> str:
    """CFBundleVersion: the number of commits, so every build of a newer checkout counts up."""
    try:
        return subprocess.run(['git', '-C', str(ROOT), 'rev-list', '--count', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip() or '1'
    except (OSError, subprocess.CalledProcessError):
        return '1'


def make_icon(scratch: Path, resources: Path) -> None:
    tool = scratch / 'make_icon'
    if not tool.is_file() or tool.stat().st_mtime < (SOURCE / 'make_icon.swift').stat().st_mtime:
        run(['xcrun', 'swiftc', '-O', '-o', tool, SOURCE / 'make_icon.swift'])
    iconset = scratch / 'OpenAmika.iconset'
    shutil.rmtree(iconset, ignore_errors=True)
    run([tool, iconset])
    run(['iconutil', '-c', 'icns', iconset, '-o', resources / 'OpenAmika.icns'])


def sign(app: Path, identity: str) -> None:
    command = ['codesign', '--force', '--options', 'runtime', '--entitlements', ENTITLEMENTS, '--sign', identity]
    command += ['--timestamp=none'] if identity == AD_HOC else ['--timestamp']
    run(command + [app])
    run(['codesign', '--verify', '--strict', '--verbose=2', app])


def notarize(app: Path, identity: str, profile: str) -> int:
    """Send the app to Apple's notary service with the keychain profile, wait, and staple the ticket."""
    if identity == AD_HOC:
        print('notarization: skipped (an ad-hoc signature cannot be notarized: sign with your Developer ID first)')
        return 0
    if not profile:
        print('notarization: skipped (no keychain profile: --keychain-profile NAME or OPENAMIKA_NOTARY_PROFILE; '
              'make one with xcrun notarytool store-credentials, see this script\'s help)')
        return 0
    with tempfile.TemporaryDirectory(prefix='openamika-notary-') as scratch:
        archive = Path(scratch) / 'OpenAmika.zip'
        run(['ditto', '-c', '-k', '--keepParent', app, archive])
        try:
            run(['xcrun', 'notarytool', 'submit', archive, '--keychain-profile', profile, '--wait'])
        except subprocess.CalledProcessError:
            print('ERROR: notarization failed; `xcrun notarytool log <submission id> --keychain-profile '
                  f'{profile}` says why')
            return 1
    run(['xcrun', 'stapler', 'staple', app])
    run(['spctl', '--assess', '--type', 'execute', '--verbose=2', app])
    print(f'OK notarized and stapled: {app}')
    return 0


def build(out: Path, identity: str, install_folder: Path) -> Path:
    swift = shutil.which('swift')
    if not swift:
        raise RuntimeError('swift was not found: install the Xcode Command Line Tools first (xcode-select --install).')
    scratch = out / 'build'
    run([swift, 'build', '-c', 'release', '--product', 'OpenAmika', '--package-path', SOURCE, '--scratch-path', scratch])
    binary = Path(run([swift, 'build', '-c', 'release', '--package-path', SOURCE, '--scratch-path', scratch,
                       '--show-bin-path'], capture_output=True, text=True).stdout.strip()) / 'OpenAmika'
    info = plistlib.loads((SOURCE / 'Info.plist').read_bytes())
    info['CFBundleVersion'] = version()
    info['OpenAmikaInstallFolder'] = str(install_folder)
    staging = out / (APP_NAME + '.new')
    shutil.rmtree(staging, ignore_errors=True)
    contents = staging / 'Contents'
    (contents / 'MacOS').mkdir(parents=True)
    (contents / 'Resources').mkdir()
    shutil.copy2(binary, contents / 'MacOS' / info['CFBundleExecutable'])
    (contents / 'Info.plist').write_bytes(plistlib.dumps(info))
    (contents / 'PkgInfo').write_text('APPL????', 'ascii')
    make_icon(scratch, contents / 'Resources')
    sign(staging, identity)
    app = out / APP_NAME
    shutil.rmtree(app, ignore_errors=True)
    staging.rename(app)
    (out / STAMP_NAME).write_text(source_digest() + '\n', 'ascii')
    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--sign', default=os.environ.get('OPENAMIKA_SIGN_IDENTITY') or AD_HOC, metavar='IDENTITY',
                    help='codesign identity (default: OPENAMIKA_SIGN_IDENTITY, else ad hoc "-")')
    ap.add_argument('--keychain-profile', default=os.environ.get('OPENAMIKA_NOTARY_PROFILE', ''), metavar='NAME',
                    help='notarytool keychain profile: notarize and staple after signing (default: '
                         'OPENAMIKA_NOTARY_PROFILE; none skips notarization)')
    ap.add_argument('--out', type=Path, default=OUT, help='folder for OpenAmika.app (default: envs/app)')
    ap.add_argument('--install-folder', type=Path, default=ROOT,
                    help='the OpenAmika folder the app runs by default (default: the checkout it is built from)')
    ap.add_argument('--test', action='store_true', help='run the app\'s tests (swift test) instead of building')
    args = ap.parse_args(argv)
    if sys.platform != 'darwin':
        print('ERROR: OpenAmika.app is built on macOS only (Windows uses pet.py and the browser).')
        return 1
    if args.test:
        swift = shutil.which('swift')
        if not swift:
            print('ERROR: swift was not found: install the Xcode Command Line Tools first (xcode-select --install).')
            return 1
        return subprocess.run([swift, 'test', '--package-path', str(SOURCE), '--scratch-path',
                               str(SOURCE / '.build')] + testing_flags(swift)).returncode
    try:
        app = build(args.out.expanduser().resolve(), args.sign, args.install_folder.expanduser().resolve())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f'ERROR: OpenAmika.app could not be built: {error}')
        return 1
    print(f'OK OpenAmika.app: {app} (signed {"ad hoc" if args.sign == AD_HOC else "as " + args.sign})')
    return notarize(app, args.sign, args.keychain_profile)


if __name__ == '__main__':
    sys.exit(main())
