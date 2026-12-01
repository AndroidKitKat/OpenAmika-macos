#!/bin/bash
# Stops only this folder's OpenAmika (double-click it in Finder, or run ./Stop_OpenAmika.command). It runs
# `launch.py --stop`, which uses the launcher's own rules for an earlier instance:
#   1. whatever the launcher recorded in logs/instance.json: the launcher itself and the services it started (TTS,
#      the MQTT broker, zigbee2mqtt, Hermes, nanoMuse - matched by pid AND executable, so a reused pid is never hit);
#   2. the core components, by script path on the command line (launcher, brain, speech, embedder, vision, messengers,
#      her desktop pet window);
#   3. a launcher started with a relative "launch.py" from this folder by this folder's brain python.
# Never by port or window title, so other Python programs and other OpenAmika folders are untouched.
ROOT="$(cd "$(dirname "$0")" && pwd -P)" || exit 1
. "$ROOT/scripts/macos_lib.sh"
PY="$(oa_brain_python)"
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
    PY="$(command -v python3)"       # launch.py --stop needs only the standard library
fi
if [ -z "$PY" ]; then
    echo 'No Python found to run the stop with: run the setup (bash scripts/setup_macos.sh), or close her window.'
    exit 1
fi
exec "$PY" -X utf8 "$ROOT/launch.py" --stop
