#!/bin/bash
# Updates OpenAmika and keeps her memory: a backup zip of memory_f, brain/memories and your settings goes into
# backups/ first, then git pulls the update and the setup installs what changed (scripts/update_openamika.sh).
# Stop her first (Stop_OpenAmika.command). A ZIP folder (not a git clone) gets the steps to update it by hand.
exec bash "$(dirname "$0")/scripts/update_openamika.sh" "$@"
