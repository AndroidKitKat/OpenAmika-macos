"""The macOS scripts (Start, Start_Pet, Stop, Update, Tailscale Serve: the .command files Finder runs on a
double-click, and scripts/update_openamika.sh): they parse, they are executable in git, and each does its job in a
throwaway copy under pytest's temp folder with stand-ins for Python, Tailscale and the setup. macOS only (plutil);
nothing is run against this checkout."""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("Start_OpenAmika.command", "Start_OpenAmika_Pet.command", "Stop_OpenAmika.command",
            "Update_OpenAmika.command", "Tailscale_Serve_OpenAmika.command")
SCRIPTS = (*COMMANDS, "scripts/update_openamika.sh")
pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS scripts (they read settings.json with plutil)")


def run(args, cwd, env=None, timeout=120):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, **(env or {})})


def copy(dst, *rels):
    for rel in rels:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst / rel)


def fake_python(path):
    """A stand-in for the brain python: prints what it was run with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/bash\necho "ran: $*"\necho "pause: $OPENAMIKA_PAUSE_ON_ERROR"\n', "ascii")
    path.chmod(0o755)


@pytest.mark.parametrize("rel", (*SCRIPTS, "scripts/macos_lib.sh"))
def test_each_script_parses_and_is_ascii(rel):
    assert (ROOT / rel).read_bytes().isascii()
    p = run(["bash", "-n", str(ROOT / rel)], ROOT)
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize("rel", SCRIPTS)
def test_each_script_is_executable_in_git_so_finder_can_run_it(rel):
    if not shutil.which("git"):
        pytest.skip("no git")
    mode = run(["git", "ls-files", "-s", rel], ROOT).stdout.split()[:1]
    assert mode == ["100755"], f"{rel}: git update-index --chmod=+x {rel}"


def test_start_runs_launch_py_with_the_brain_python_from_settings_json(tmp_path):
    copy(tmp_path, "Start_OpenAmika.command", "Start_OpenAmika_Pet.command", "scripts/macos_lib.sh")
    start = str(tmp_path / "Start_OpenAmika.command")
    p = run([start], tmp_path.parent)
    assert p.returncode == 1 and "settings.json not found" in p.stdout and "bash scripts/setup_macos.sh" in p.stdout
    (tmp_path / "settings.json").write_text('{"brain_python": "envs\\\\brain\\\\Scripts\\\\python.exe"}', "utf-8")
    p = run([start], tmp_path.parent)
    assert p.returncode == 1 and f"not found: {tmp_path.resolve()}/envs/brain/bin/python" in p.stdout   # read the macOS way
    fake_python(tmp_path / "envs" / "brain" / "bin" / "python")
    p = run([str(tmp_path / "Start_OpenAmika_Pet.command"), "--no-browser"], tmp_path.parent)    # from any folder
    assert p.returncode == 0, p.stdout + p.stderr
    assert f"ran: -X utf8 {tmp_path.resolve()}/launch.py --pet --no-browser" in p.stdout
    assert "pause: 1" in p.stdout                       # a launcher that fails keeps the window open


def test_stop_stops_this_folders_openamika_and_leaves_another_folders(tmp_path):
    mine, other = tmp_path / "mine", tmp_path / "other"
    copy(mine, "launch.py", "Stop_OpenAmika.command", "scripts/macos_lib.sh")
    (mine / "settings.json").write_text(f'{{"brain_python": "{sys.executable}", "chat_port": 1}}', "utf-8")
    sleep = "import time; time.sleep(60)"
    ours = subprocess.Popen([sys.executable, "-c", sleep, str(mine.resolve() / "brain" / "webui.py")])
    theirs = subprocess.Popen([sys.executable, "-c", sleep, str(other.resolve() / "brain" / "webui.py")])
    try:
        p = run([str(mine / "Stop_OpenAmika.command")], tmp_path)
        assert p.returncode == 0, p.stdout + p.stderr
        assert f"Stopping PID {ours.pid}: core" in p.stdout and "Processes stopped: 1" in p.stdout
        assert ours.wait(timeout=10) is not None and theirs.poll() is None
    finally:
        for proc in (ours, theirs):
            proc.kill()
            proc.wait()


def fake_tailscale(bin_dir, log):
    bin_dir.mkdir(parents=True, exist_ok=True)
    tool = bin_dir / "tailscale"
    tool.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n'
                    'if [ "$1" = status ]; then echo \'{"Self": {"DNSName": "amika-mac.tail1234.ts.net."}}\'; fi\n', "ascii")
    tool.chmod(0o755)


def test_tailscale_serve_maps_her_port_from_settings_json_and_removes_it(tmp_path):
    copy(tmp_path, "Tailscale_Serve_OpenAmika.command", "scripts/macos_lib.sh")
    (tmp_path / "settings.json").write_text('{"chat_port": 53111}', "utf-8")
    log = tmp_path / "calls.log"
    fake_tailscale(tmp_path / "bin", log)
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"}
    p = run([str(tmp_path / "Tailscale_Serve_OpenAmika.command")], tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "serve --bg --https=8447 http://127.0.0.1:53111" in log.read_text()
    assert "https://amika-mac.tail1234.ts.net:8447/" in p.stdout
    p = run([str(tmp_path / "Tailscale_Serve_OpenAmika.command"), "OFF"], tmp_path, env)
    assert p.returncode == 0 and log.read_text().splitlines()[-1] == "serve --https=8447 off"


# ---- Update_OpenAmika.command (scripts/update_openamika.sh) ------------------------------------------------------
UPDATE = "scripts/update_openamika.sh"
BUILD_F = '{\n  "user_name": "",\n  "city": "",\n  "language": "en",\n  "auto_open": true%s\n}\n'
MEMORY, SETTINGS = b'{"turns": 412}', b'{"ui_port": 53000}'


def test_it_backs_up_her_memory_and_every_settings_file_before_git_runs():
    text = (ROOT / UPDATE).read_text("ascii")
    for item in ("memory_f", "brain/memories", "settings.json", "brain/.env", "config/seed.json", "config/ollama.json",
                 "config/voice_map.json", "config/tools.json", "config/messengers.json"):
        assert f" {item} " in text, item
    code = text[text.index('ROOT="$('):]                     # after the header comment, which names the steps too
    order = [code.index(marker) for marker in ("She is running", "update-$stamp.zip", "stash push", "pull --ff-only",
                                               "stash pop", "setup_macos.sh\" --check", "setup_tts.py\" --verify")]
    assert order == sorted(order)
    assert "checkout --theirs" in text                       # a conflict keeps the person's own version


def git(cwd, *args):
    p = run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args], cwd)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


@pytest.fixture
def clone(tmp_path):
    """`her`: a clone with the update script, a memory and a settings file. Its origin then gets one more line in a
    file the Setup page writes, and a setup that only answers "all in place"."""
    if not shutil.which("git") or not shutil.which("zip"):
        pytest.skip("needs git and zip")
    origin, her = tmp_path / "origin", tmp_path / "her"
    (origin / "config").mkdir(parents=True)
    copy(origin, UPDATE, "scripts/macos_lib.sh", "Update_OpenAmika.command")
    (origin / "scripts" / "setup_macos.sh").write_text("exit 0\n", "ascii")
    (origin / ".gitignore").write_text("memory_f/\nsettings.json\nbackups/\n", "ascii")
    (origin / "config" / "build_f.json").write_text(BUILD_F % "", "ascii")
    git(tmp_path, "init", "-q", "-b", "main", "origin")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "with the update script")
    git(tmp_path, "clone", "-q", "origin", "her")
    (origin / "config" / "build_f.json").write_text(BUILD_F % ',\n  "silence_remarks": "normal"', "ascii")
    git(origin, "commit", "-q", "-am", "the update")
    (her / "memory_f").mkdir()
    (her / "memory_f" / "ledger.json").write_bytes(MEMORY)
    (her / "settings.json").write_bytes(SETTINGS)
    return her


def update(her):
    p = run([str(her / "Update_OpenAmika.command")], her.parent)
    assert (her / "memory_f" / "ledger.json").read_bytes() == MEMORY
    assert (her / "settings.json").read_bytes() == SETTINGS
    return p


def test_the_update_keeps_her_memory_and_backs_it_up_first(clone):
    her = clone
    (her / "config" / "build_f.json").write_text(BUILD_F.replace('"user_name": ""', '"user_name": "Rin"') % "", "ascii")
    p = update(her)
    assert p.returncode == 0 and "Updated. Start her" in p.stdout, p.stdout + p.stderr
    build_f = json.loads((her / "config" / "build_f.json").read_text("ascii"))
    assert build_f["user_name"] == "Rin" and build_f["silence_remarks"] == "normal"      # her line and the update's
    (backup,) = (her / "backups").glob("update-*.zip")
    with zipfile.ZipFile(backup) as z:
        assert {"memory_f/ledger.json", "settings.json", "config/build_f.json"} <= set(z.namelist())
        assert z.read("memory_f/ledger.json") == MEMORY
        assert '"Rin"' in z.read("config/build_f.json").decode()                          # taken before git ran
    assert git(her, "stash", "list") == ""


def test_a_file_both_sides_changed_keeps_the_persons_version(clone):
    her = clone
    edited = BUILD_F.replace('"auto_open": true', '"auto_open": false') % ""             # the line the update changes
    (her / "config" / "build_f.json").write_text(edited, "ascii")
    p = update(her)
    assert p.returncode == 0 and "Your version is kept:" in p.stdout and "config/build_f.json" in p.stdout
    assert (her / "config" / "build_f.json").read_text("ascii") == edited                 # no conflict markers
    assert git(her, "status", "--porcelain", "--untracked-files=no").split() == ["M", "config/build_f.json"]
    assert "OpenAmika update" in git(her, "stash", "list")


def test_the_update_refuses_while_she_runs_and_changes_nothing(clone):
    her = clone
    core = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(her.resolve() / "brain" / "webui.py")])
    try:
        time.sleep(0.2)
        p = update(her)
    finally:
        core.kill()
        core.wait()
    assert p.returncode == 1 and "She is running" in p.stdout and not (her / "backups").exists()
    assert git(her, "log", "--oneline").count("\n") == 1                                  # not pulled


def test_a_zip_folder_gets_the_steps_by_hand_after_the_backup(tmp_path):
    copy(tmp_path, UPDATE, "scripts/macos_lib.sh")
    (tmp_path / "memory_f").mkdir()
    (tmp_path / "memory_f" / "ledger.json").write_bytes(MEMORY)
    p = run(["bash", str(tmp_path / UPDATE)], tmp_path, {"GIT_CEILING_DIRECTORIES": str(tmp_path.parent)})
    assert p.returncode == 2 and "not a git clone" in p.stdout
    (backup,) = (tmp_path / "backups").glob("update-*.zip")
    assert zipfile.ZipFile(backup).read("memory_f/ledger.json") == MEMORY
