#!/bin/bash
# Starts OpenAmika in this Terminal window (double-click it in Finder, or run ./Start_OpenAmika.command): grace
# cleanup of an earlier instance, pre-flight lights, then every service and component (full logs in logs/).
# Uses the brain python from settings.json to run launch.py; Ctrl+C here (or Stop_OpenAmika.command) stops everything
# the launcher started, and so does closing this window. If the launcher fails, the error stays on screen, then the
# path of logs/launcher.log, then "Press Enter". Arguments are passed on to launch.py (--pet, --no-browser, --check).
ROOT="$(cd "$(dirname "$0")" && pwd -P)" || exit 1
cd "$ROOT" || exit 1
. "$ROOT/scripts/macos_lib.sh"
if [ ! -f settings.json ]; then
    echo 'settings.json not found: set OpenAmika up first (README.md, "Set her up"):'
    echo '    bash scripts/setup_macos.sh'
    echo 'It makes her environments and settings.json; then scripts/setup_tts.py installs her voice and Live2D model.'
    exit 1
fi
if ! PY="$(oa_brain_python)"; then
    echo 'Could not read brain_python from settings.json'
    exit 1
fi
if [ ! -x "$PY" ]; then
    echo "The brain python named in settings.json was not found: $PY"
    echo 'Run the setup first (it makes the environments):'
    echo '    bash scripts/setup_macos.sh'
    echo 'or fix the path in settings.json.'
    exit 1
fi
# the window waits for Enter after a failure instead of closing (launch.py keep_window_open)
export OPENAMIKA_PAUSE_ON_ERROR=1
echo 'OpenAmika is starting here. Your browser opens her page when she is ready; its address is at the top'
echo '(http://localhost:53000 unless settings.json names another port).'
exec "$PY" -X utf8 "$ROOT/launch.py" "$@"
