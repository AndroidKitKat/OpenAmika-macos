#!/bin/bash
# Expose this OpenAmika over your tailnet via HTTPS (Tailscale Serve).
#   ./Tailscale_Serve_OpenAmika.command        -> add the mapping (persists across reboots)
#   ./Tailscale_Serve_OpenAmika.command off    -> remove it
# The app itself stays bound to 127.0.0.1; tailscaled terminates HTTPS with a real
# certificate, so the microphone works from phones (getUserMedia needs a secure context).
ROOT="$(cd "$(dirname "$0")" && pwd -P)" || exit 1
cd "$ROOT" || exit 1
. "$ROOT/scripts/macos_lib.sh"
SERVE_PORT=8447

# the CLI on the PATH, else the one inside the Tailscale app (Mac App Store and standalone builds)
TS="$(command -v tailscale)"
if [ -z "$TS" ] && [ -x /Applications/Tailscale.app/Contents/MacOS/Tailscale ]; then
    TS=/Applications/Tailscale.app/Contents/MacOS/Tailscale
fi
if [ -z "$TS" ]; then
    echo 'Tailscale CLI not found. Install Tailscale and sign in first.'
    exit 1
fi

CHAT="$(oa_setting chat_port)"
[ -n "$CHAT" ] || CHAT=53000

if [ "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" = off ]; then
    "$TS" serve --https="$SERVE_PORT" off
    echo "Tailscale Serve mapping on port $SERVE_PORT removed."
    exit 0
fi

if ! "$TS" serve --bg --https="$SERVE_PORT" "http://127.0.0.1:$CHAT"; then
    echo 'Serve failed. Is HTTPS enabled for your tailnet (MagicDNS + HTTPS certificates)?'
    exit 1
fi

TSHOST="$("$TS" status --json | plutil -extract Self.DNSName raw -o - - 2>/dev/null)"
echo
echo 'OpenAmika on your tailnet (any of your devices):'
echo "    https://${TSHOST%.}:$SERVE_PORT/"
echo 'The mapping is tailnet-only and persists across reboots. Remove with:'
echo '    ./Tailscale_Serve_OpenAmika.command off'
