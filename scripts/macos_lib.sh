# Shared by OpenAmika's macOS scripts (sourced, not run). The caller sets ROOT to the OpenAmika folder first.
# settings.json is read with plutil, which is part of macOS, so no Python is needed to find the brain python.

# oa_setting KEY: the value at KEY (a.b for a nested key) in settings.json; nothing and status 1 when it is not there.
oa_setting() {
    plutil -extract "$1" raw -o - "$ROOT/settings.json" 2>/dev/null
}

# oa_native PATH: a path from settings.json as macOS reads it. A path written the Windows way (the shipped
# settings.example.json) has backslashes for separators and a venv's Scripts\python.exe for its bin/python;
# a relative path is taken from this folder (launch.py PosixHost.native_path does the same).
oa_native() {
    local path="${1//\\//}"
    path="$(printf '%s' "$path" | sed -E 's#(^|/)Scripts/pythonw?(\.exe)?$#\1bin/python#')"
    case "$path" in
        /*) printf '%s\n' "$path" ;;
        *) printf '%s\n' "$ROOT/$path" ;;
    esac
}

# oa_brain_python: settings.json's brain_python as an absolute path; status 1 when settings.json does not name one.
oa_brain_python() {
    local py
    py="$(oa_setting brain_python)" || return 1
    [ -n "$py" ] || return 1
    oa_native "$py"
}
