#!/bin/bash
# Updates OpenAmika in place and keeps her memory: the macOS twin of scripts/update_openamika.ps1.
# Update_OpenAmika.command runs it (double-click that file).
#
#   1. Refuses while she is running from this folder (her launcher, brain, speech, embedder, vision or messengers):
#      stop her first (Stop_OpenAmika.command, or Ctrl+C in her window).
#   2. Backs up her memory and your settings into backups/update-<yyyyMMdd-HHmm>.zip:
#        memory_f/, brain/memories/, settings.json, brain/.env, config/seed.json, config/ollama.json,
#        config/voice_map.json, config/tools.json, config/messengers.json, and the tracked files the pages change
#        (config/build_f.json, config/word_replace.json, config/llm_roles.json, brain/*.txt, brain/scenes.json).
#   3. git stash, git pull --ff-only, git stash pop. Her memory and your settings are git-ignored, so the pull never
#      touches them. A file you edited that the update changed too (her persona, most often) keeps your version; the
#      update's version of a persona file is in brain/defaults/.
#   4. Checks her setup (scripts/setup_macos.sh --check, scripts/setup_tts.py --verify) and runs the setup
#      when something changed (it installs only what is new).
# A folder that is not a git clone (the ZIP) gets the ZIP steps of README.md instead.

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)" || exit 1
cd "$ROOT" || exit 1
. "$ROOT/scripts/macos_lib.sh"

say() { printf '%s\n' "$1"; }

say "OpenAmika update - $ROOT"

# ---- 1. not while she runs ----------------------------------------------------------------------------------------
running=0
while read -r pid args; do
    for target in launch.py brain/webui.py speech/api.py brain/embed_server.py vision/vlm_service.py messengers/service.py; do
        case "$args" in *"$ROOT/$target"*) running=1 ;; esac
    done
done <<EOF
$(ps -A -ww -o pid=,args=)
EOF
launcher_pid="$(plutil -extract launcher_pid raw -o - "$ROOT/logs/instance.json" 2>/dev/null)"
if [ -n "$launcher_pid" ]; then
    case "$(ps -p "$launcher_pid" -o args= 2>/dev/null)" in *launch.py*) running=1 ;; esac
fi
if [ "$running" = 1 ]; then
    say ''
    say 'She is running. Stop her first: double-click Stop_OpenAmika.command (or press Ctrl+C in her window),'
    say 'then double-click Update_OpenAmika.command again. Nothing was changed.'
    exit 1
fi

# ---- 2. back up her memory and your settings ------------------------------------------------------------------------
stamp="$(date +%Y%m%d-%H%M)"
zip_path="$ROOT/backups/update-$stamp.zip"
items=()
for rel in memory_f brain/memories settings.json brain/.env config/seed.json config/ollama.json config/voice_map.json \
           config/tools.json config/messengers.json config/build_f.json config/word_replace.json config/llm_roles.json \
           brain/scenes.json brain/*.txt; do
    [ -e "$rel" ] && items+=("$rel")
done
if [ "${#items[@]}" -gt 0 ]; then
    if ! mkdir -p "$ROOT/backups" || ! zip -q -r "$zip_path" "${items[@]}"; then
        say "Could not write the backup ($zip_path). Nothing was changed."
        say 'Free some disk space, or copy the memory_f and brain/memories folders somewhere safe by hand, then try again.'
        exit 1
    fi
    say "Backed up her memory and your settings ($(zipinfo -1 "$zip_path" | grep -vc '/$') files): $zip_path"
else
    say 'Nothing to back up yet (no memory and no settings in this folder).'
fi

# ---- 3. the update itself -----------------------------------------------------------------------------------------
is_clone=0
if command -v git >/dev/null 2>&1; then
    top="$(git -C "$ROOT" rev-parse --show-toplevel 2>/dev/null)"
    if [ -n "$top" ] && [ "$(cd "$top" && pwd -P)" = "$ROOT" ]; then
        is_clone=1
    fi
fi
if [ "$is_clone" != 1 ]; then
    say ''
    say 'This folder is not a git clone (it came from a ZIP, or Git is not installed), so it cannot update itself.'
    say 'Her memory is safe in the backup above. To update a ZIP folder (README.md, "Updating her", the ZIP path):'
    say '  1. Download and unzip the new ZIP next to this folder.'
    say '  2. Copy these from this folder into the new one: memory_f, brain/memories, settings.json, brain/.env,'
    say '     config/seed.json, config/ollama.json, config/voice_map.json, config/tools.json, config/messengers.json'
    say '  3. In the new folder, run the two setup lines again, then Start_OpenAmika.command.'
    exit 2
fi

stashed=0
if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]; then
    if ! git -C "$ROOT" stash push -m "OpenAmika update $stamp"; then
        say 'git could not put your own changes aside (git stash). Nothing was updated; her memory is in the backup.'
        exit 1
    fi
    stashed=1
fi
git -C "$ROOT" pull --ff-only
pulled=$?
if [ "$stashed" = 1 ] && ! git -C "$ROOT" stash pop; then
    conflicts="$(git -c core.quotepath=false -C "$ROOT" diff --name-only --diff-filter=U)"
    if [ -n "$conflicts" ]; then
        # keep the person's version of every file both sides changed; theirs = the stash (the person's edits)
        git -C "$ROOT" checkout --theirs -- . 2>/dev/null
        git -C "$ROOT" reset -q 2>/dev/null
        say ''
        say 'These files had your own changes and the update changed them too. Your version is kept:'
        printf '%s\n' "$conflicts" | sed 's/^/  /'
        say "The update's version of a persona file is in brain/defaults/ (Setup -> Personality can reset to it)."
        say "Her memory is safe, and also in $zip_path. Your changes stay in git's stash list as well (git stash list)."
    else
        say 'git could not put your own changes back (git stash pop). They are in git stash list; her memory is in the backup.'
    fi
fi
if [ "$pulled" != 0 ]; then
    say ''
    say 'git pull did not work (no internet, or this folder has changes git cannot merge). Nothing was updated.'
    say "Her memory is safe, and also in $zip_path."
    exit 1
fi

# ---- 4. install what changed ----------------------------------------------------------------------------------------
say ''
say 'Checking her setup...'
if [ -f "$ROOT/scripts/setup_macos.sh" ]; then
    if ! bash "$ROOT/scripts/setup_macos.sh" --check; then
        say 'The update needs new parts: running the setup now (it skips everything that is in place).'
        bash "$ROOT/scripts/setup_macos.sh"
    fi
else
    say 'scripts/setup_macos.sh is not in this folder: run the setup by hand if she does not start.'
fi
py="$(oa_brain_python)" || py="$ROOT/envs/brain/bin/python"
if [ -x "$py" ]; then
    if ! "$py" -X utf8 "$ROOT/scripts/setup_tts.py" --verify; then
        say 'Her voice or her model needs new files: running scripts/setup_tts.py (type yes if it asks).'
        "$py" -X utf8 "$ROOT/scripts/setup_tts.py"
    fi
fi
say ''
say "Updated. Start her: double-click Start_OpenAmika.command. Her memory backup: $zip_path"
exit 0
