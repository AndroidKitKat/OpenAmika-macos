#!/bin/sh
# OpenAmika setup for macOS on Apple Silicon: her brain, her ears (speech recognition), her memory and her eyes, with
# their models, settings.json and brain/.env, and OpenAmika.app (envs/app/OpenAmika.app, built from app-macos/ when the
# Xcode Command Line Tools are installed; its pet mode is her desktop pet window). Her ears and eyes run on the Mac's GPU through MLX, her memory
# through PyTorch's Metal backend ("mps"). One step is left after it, and the person runs it: her voice and her Live2D
# model, from scripts/setup_tts.py, which asks them to accept her license (the summary prints the command).
#
# Run it in Terminal from the OpenAmika folder:
#
#   bash scripts/setup_macos.sh
#   bash scripts/setup_macos.sh --cpu           # the CPU instead of the GPU
#   bash scripts/setup_macos.sh --vision off    # without her camera eyes
#   bash scripts/setup_macos.sh --check         # what is missing (the app included); changes nothing; exit 1 then
#
# This script only finds Python 3.11 (else 3.12) and runs scripts/setup_core.py with it (every option above is passed
# through); that one does the work and ends with a summary: one OK / -- / !! line per part, each !! with its fix.
# Running it again is safe: what is already installed is checked and skipped, and downloads resume.
#
# Python is looked for on PATH (python3.11), then in Homebrew (brew install python@3.11), then among the Pythons uv
# manages (uv python find); with uv and no Python 3.11 at all, uv installs one for this user (uv python install 3.11).
# It must be an arm64 Python: one under Rosetta (x86_64) has no Metal build of torch.

root=$(cd "$(dirname "$0")/.." && pwd)
caller_dir=$(pwd)
cd "$root" || exit 1
if [ ! -f "$root/launch.py" ]; then
    echo '[setup] This script belongs in the scripts folder of OpenAmika; run it from there.'
    exit 1
fi
export OPENAMIKA_CALLER_DIR="$caller_dir"
export OPENAMIKA_CALLER_SHELL="$(basename "${SHELL:-sh}")"

arch=arm64
[ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] || arch=$(uname -m)
uv=$(command -v uv || { [ -x /opt/homebrew/bin/uv ] && echo /opt/homebrew/bin/uv; })

# the Python $1 when it is version $2 for this Mac's architecture
fits() {
    [ -n "$1" ] && [ -x "$1" ] || return 1
    [ "$("$1" -c 'import platform, sys; print("%d.%d" % sys.version_info[:2], platform.machine())' 2>/dev/null)" = "$2 $arch" ]
}

find_python() {
    for want in 3.11 3.12; do
        for candidate in "$(command -v "python$want")" "/opt/homebrew/opt/python@$want/bin/python$want" \
                         "/usr/local/opt/python@$want/bin/python$want" \
                         "$([ -n "$uv" ] && "$uv" python find --no-project "$want" 2>/dev/null)"; do
            if fits "$candidate" "$want"; then
                echo "$candidate"
                return 0
            fi
        done
    done
    return 1
}

python=$(find_python)
if [ -z "$python" ] && [ -n "$uv" ]; then
    echo '[setup] no Python 3.11 found: uv installs one for this user (uv python install 3.11)'
    "$uv" python install 3.11 && python=$(find_python)
fi
if [ -z "$python" ]; then
    echo ''
    echo "[setup] Python 3.11 ($arch) was not found. OpenAmika needs Python 3.11 (3.12 works too):"
    echo '          - with Homebrew:  brew install python@3.11'
    echo '          - or with uv:     uv python install 3.11'
    echo '        It must be a native arm64 Python on Apple Silicon (not one running under Rosetta).'
    echo '        Python 3.13 and newer do not work: her voice server needs numpy 1.26.4, which has no wheels for'
    echo '        them. Another Python can stay installed next to 3.11. Then run this script again:'
    echo "          cd \"$root\""
    echo '          sh scripts/setup_macos.sh'
    exit 1
fi

echo "[setup] using $python"
exec "$python" -X utf8 "$root/scripts/setup_core.py" "$@"
