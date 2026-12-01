# OpenAmika.app (macOS)

Double-click OpenAmika.app and she starts: the app runs the pre-flight, starts her services, shows each one coming
up, then shows her page in its own window. Quit stops everything the app started. The app is a native shell (AppKit,
WebKit, ServiceManagement) around the existing Python services. `launch.py` still does the real work: start order,
health checks and cleanup.

## Build, sign and notarize

You need the Xcode Command Line Tools (`xcode-select --install`). Full Xcode is not needed.

```sh
python3 app-macos/build.py                 # envs/app/OpenAmika.app, signed ad hoc, for this Mac
python3 app-macos/build.py --test          # the app's own tests (swift test)
open envs/app/OpenAmika.app                # or double-click it; drag it to /Applications if you like
```

`bash scripts/setup_macos.sh` builds the app too, and builds it again when `app-macos/` changes.

To sign with your Developer ID and notarize:

```sh
security find-identity -v -p codesigning                 # the exact name of your "Developer ID Application" identity
xcrun notarytool store-credentials openamika-notary \
    --apple-id <your Apple ID> --team-id <TEAMID>        # once; it asks for an app-specific password and keeps it
                                                         # in your keychain
export OPENAMIKA_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)"
export OPENAMIKA_NOTARY_PROFILE=openamika-notary
python3 app-macos/build.py                               # signs, submits, waits, staples, then checks with spctl
```

`--sign` and `--keychain-profile` do the same as the two variables. Without a profile, or with the ad-hoc
signature, the build skips notarization and says so. The script never asks for an Apple credential, and never prints
or stores one: `notarytool` reads the profile from your keychain.

Every signature uses the hardened runtime and `OpenAmika.entitlements`:

- `com.apple.security.device.audio-input` and `com.apple.security.device.camera`, for her page in the window and in
  her desktop pet window.
- No App Sandbox. The app runs `launch.py` and the setups with the Python environments in your OpenAmika folder, and
  a sandboxed app may not run them. The Pythons are separate processes with their own signatures, so the app needs no
  JIT, unsigned-memory or library-validation exception. WebKit runs pages in its own signed processes.

macOS keeps the microphone answer for one signature. The ad-hoc signature changes with every build, so macOS asks
again after a rebuild. A Developer ID signature keeps the answer across builds.

## What lives where

| what | where |
|---|---|
| the app: one executable, no Python, no models, none of her voice or Live2D files | `envs/app/OpenAmika.app` (or wherever you copy it) |
| her install: environments, models, voice, `settings.json`, memory | the OpenAmika folder: by default the checkout the app was built from (`OpenAmikaInstallFolder` in its Info.plist); **OpenAmika > Choose OpenAmika Folder…** changes it (the `InstallFolder` user default) |
| the app's log | `<folder>/logs/app.log`, next to `launcher.log` and each service's log |
| her window's web data | a WebKit profile of its own per folder (macOS 14 and newer) |
| the launcher the app started, for a restart after a crash of the app | the `LauncherPID` and `LauncherFolder` user defaults |
| one running copy of the app | an flock on `~/Library/Caches/OpenAmika/app.lock` |

Her voice and her Live2D model belong to MekaHime and must never be inside the bundle: their license forbids
redistribution. The app runs them where `scripts/setup_tts.py` installed them.

## Processes

```
OpenAmika.app (app mode)
 ├─ zsh -l → launch.py --check                      pre-flight; writes logs/preflight.json
 ├─ zsh -l → launch.py --no-browser                 the launcher: tts, embedder, brain, vision, speech, messengers
 │            └─ speech/api.py → pet.py → OpenAmika pet …   her desktop pet window: the same executable
 ├─ zsh -l → scripts/setup_macos.sh                 when the person asks for the setup
 ├─ zsh -l → scripts/setup_tts.py --accept-voice-license    only after the person accepted her license in the app
 └─ launch.py --stop                                after every stop: the idempotent sweep
```

The children start through a login shell, so they get the same `PATH` and variables as `Start_OpenAmika.command`.
Every child gets `OPENAMIKA_APP`, the path of the app's own executable. `pet.py` hands its process over to that
executable (`OpenAmika pet …`). `speech/pet_window.py` and `launch.py --pet` count her window as installed when that
path exists. So her desktop pet window is this app wherever it was copied: one bundle id, `org.openamika.app`, and one
microphone question. Without the app (Start_OpenAmika.command), `pet.py` uses `envs/app/OpenAmika.app`.

The pet process runs from the app's bundle, so macOS takes it for the running app. A double-click on the app while
only her pet window runs reaches the pet process. It answers by starting the app (`applicationShouldHandleReopen`). A
second copy of the app finds `app.lock` held, asks the first copy to show its window and leaves.

## Lifecycle

`Sources/OpenAmikaCore/Lifecycle.swift` is a state machine with no AppKit and no processes. The shell
(`Controller.swift`) sends it events. It returns the next phase, which the window and the menu-bar item show, and the
effects the shell carries out.

```
idle ─start→ inspecting ─problem→ notInstalled ─setup(core)→ settingUp ─exit 0→ inspecting
                │ └─running copy→ starting(attached)
                └─ready→ checking ─red rows→ needsSetup ─setup(voice)→ voiceLicense ─accept→ settingUp
                            │                 └─startAnyway┐              └─decline→ needsSetup
                            └─all clear→ starting(nil) ←────┘
starting(nil) ─launcherStarted(pid)→ starting(ours) ─speech answers→ running ─stop/restart/quit→ stopping → idle | inspecting | quit
starting / running ─speech fails, launcher exits, or no answer after a sleep→ failed
```

| phase | what the window shows | what the shell does |
|---|---|---|
| `idle` | "Amika is resting", Start | nothing runs |
| `inspecting` | spinner | reads the folder and `settings.json`, looks for a running copy (`logs/instance.json`, then `ps` for this folder's `launch.py`, then her page's health URL) |
| `notInstalled(problem)` | the problem, Run the Setup, Choose Folder | – |
| `checking` | spinner | `launch.py --check`, then reads `logs/preflight.json` |
| `needsSetup(advice)` | the red rows, the setups that fix them, Start Anyway | – |
| `voiceLicense(terms)` | the terms `setup_tts.py --print-voice-license` prints, an unticked consent box, Accept and Install (off until the box is ticked; never the default button), Not Now (Esc) | – |
| `settingUp(kind)` | the setup's output as it runs | the setup script |
| `starting(owner, board)` | one row per service, seconds elapsed | spawns `launch.py --no-browser`; polls each health URL and reads `logs/launcher.log` for this launcher's lines |
| `running(owner, board)` | her page; a banner names a part that does not work, with its log | polls every 3 s |
| `stopping(then)` | spinner | SIGINT to the launcher (it stops what it started, in order), then SIGTERM, then SIGKILL; then `launch.py --stop`; then waits until her ports are free |
| `failed(failure)` | the title, the reason, the log path, Restart or Start Again, and Stop while something may still run | – |

`Owner` says who stops her: `.ours(pid)` is the launcher this app started, or one it started before it crashed, found
again by its pid. Quit stops it. `.attached` is a copy started elsewhere, for example from Terminal. Quit leaves it
running, and Stop runs `launch.py --stop`.

A service row comes from two sources. A health URL that answers wins. Otherwise the row shows what the launcher logged
for it (`started`, `exited with code N — see logs/<name>.log`, `no answer after Ns`). A service that answered counts
as up until it misses three checks in a row.

After a sleep the shell checks the launcher and her page. When the launcher is gone, the window says "OpenAmika
stopped while your Mac was asleep" and offers Restart. When her page does not answer, the window says so with the log.
Her page reconnects its own socket.

## Her window

- `WKWebView` on `http://localhost:<chat_port>/use`. The microphone and the camera are granted to her own origin
  (any loopback name, her port). Other origins get WebKit's prompt. macOS asks once whether OpenAmika may use them.
- Audio starts without a click (`mediaTypesRequiringUserActionForPlayback = []`).
- A link to another site opens in the default browser, and so does a `window.open` to one. Her own pages stay in the
  window.
- JavaScript alerts, confirms, prompts and file pickers are native sheets.
- The standard App, Edit (Undo, Cut, Copy, Paste, Select All, Find), View (Reload, zoom, Full Screen) and Window
  menus. The **Amika** menu has Start/Stop, Restart, Show Desktop Pet, Check Installation and Open Logs.
- The window reopens where it was left (`setFrameAutosaveName`). Closing it leaves her running. The Dock icon or
  **Open Window** brings it back.
- **Show Desktop Pet** presses her page's own Desktop pet button, so she moves the way she always does. Her pet
  window's "full page" brings her back to this window, not to a browser tab.
- The menu-bar item shows her status and has Open Window, Show Desktop Pet, Start/Stop, Restart, Open Logs, Start at
  Login (`SMAppService.mainApp`) and Quit.
- The icon is drawn by `make_icon.swift` at build time. It contains none of her art.

## Code

| file | what it holds |
|---|---|
| `Sources/OpenAmikaCore/Install.swift` | the folder, `settings.json` as an `Install` (services in start order, health URLs, ports), what a health answer means |
| `Sources/OpenAmikaCore/Preflight.swift` | `logs/preflight.json`, and which setup fixes a red row |
| `Sources/OpenAmikaCore/Board.swift` | the launcher's log lines as events, the service rows, a running copy from `instance.json` or `ps` |
| `Sources/OpenAmikaCore/Lifecycle.swift` | the state machine |
| `Sources/PetWindow/PetWindow.swift` | her desktop pet window (the pet.py contract, README_IF_YOU_ARE_AI_AGENT.md §8.2), moved here from `pet-macos/` |
| `Sources/OpenAmika/main.swift` | `OpenAmika pet …` is her pet window; anything else is the app |
| `Sources/OpenAmika/Controller.swift` | the shell: carries out the effects |
| `Sources/OpenAmika/Shell.swift` | the app log, child processes, health checks |
| `Sources/OpenAmika/AppDelegate.swift` | menus, the menu-bar item, login item, sleep and wake, quit, one copy |
| `Sources/OpenAmika/MainWindow.swift` | the window: the panel, her page |
| `Sources/OpenAmika/Debug.swift` | a debug mode for a Mac nobody can look at (below) |
| `Tests/OpenAmikaCoreTests/` | Swift Testing: the lifecycle, the folder, the pre-flight, the launcher's log |
| `build.py`, `make_icon.swift`, `Info.plist`, `OpenAmika.entitlements` | the bundle |

## Checking it without a screen

`open envs/app/OpenAmika.app --args -InstallFolder <folder> -SnapshotFolder <dir>` uses that folder for this run
only and saves a PNG of the window at every phase change, and one of her page after it loads. While the snapshot
folder is set, the distributed notification `org.openamika.app.debug` with the object `open-window`, `show-pet`,
`start-stop`, `restart`, `open-logs`, `snapshot` or `quit` runs the same action as the menu item; `setup-voice` and
`not-now` show her license and decline it (there is no action that accepts it). Without
`SnapshotFolder` none of this is active.
