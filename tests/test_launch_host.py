"""launch.py's HOST seam: what differs between Windows and macOS. The path rules run on every platform; the process,
port, stop and close-window behaviour runs for real on macOS (ps, lsof, signals) and is skipped on Windows, where
tests/test_launch_ports.py and the rest cover the Windows side. Offline: only processes this test starts are stopped."""
import importlib.util
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("openamika_launch_host", ROOT / "launch.py")
launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch)
if str(ROOT / "brain") not in sys.path:
    sys.path.insert(0, str(ROOT / "brain"))
import f_tools  # noqa: E402

posix_only = pytest.mark.skipif(os.name == "nt", reason="ps, lsof and signals: the macOS side of the seam")
POSIX = launch.PosixHost()


def test_this_platform_gets_its_own_host():
    assert isinstance(launch.HOST, launch.WindowsHost if os.name == "nt" else launch.PosixHost)
    assert launch.SETUP_CORE == launch.HOST.setup_core
    assert launch.WindowsHost.setup_core == r"powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1"
    assert launch.PosixHost.setup_core == "bash scripts/setup_macos.sh"
    assert (ROOT / launch.WindowsHost.stop_script).is_file() and (ROOT / launch.PosixHost.stop_script).is_file()


@pytest.mark.parametrize("written, read", [
    (r"envs\brain\Scripts\python.exe", "envs/brain/bin/python"),             # the shipped settings.example.json
    (r"vendor\tts-engine\.venv\Scripts\python.exe", "vendor/tts-engine/.venv/bin/python"),
    (r"vendor\tts-engine", "vendor/tts-engine"),
    ("Nanomuse/venv/Scripts/nanomuse.exe", "Nanomuse/venv/bin/nanomuse"),
    ("envs/brain/Scripts/pythonw.exe", "envs/brain/bin/python"),
    ("envs/brain/bin/python", "envs/brain/bin/python"),                       # what the macOS setup writes
    ("/opt/homebrew/bin/mosquitto", "/opt/homebrew/bin/mosquitto"),
    ("tools/Scripts.txt", "tools/Scripts.txt"),
    ("C:/OpenAmika/envs/brain/Scripts/python.exe", "C:/OpenAmika/envs/brain/Scripts/python.exe"),   # a drive path stays
])
def test_a_path_written_the_windows_way_is_read_the_macos_way(written, read):
    assert POSIX.native_path(written) == read
    assert launch.WindowsHost().native_path(written) == written            # Windows reads what was written


@posix_only
def test_a_venv_python_that_links_out_of_the_folder_is_shown_as_written(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    (tmp_path / "envs" / "brain" / "bin").mkdir(parents=True)
    (tmp_path / "envs" / "brain" / "bin" / "python").symlink_to(sys.executable)
    assert launch.shown(tmp_path / "envs" / "brain" / "bin" / "python") == "envs/brain/bin/python"
    assert launch.shown("/usr/bin/true") == "/usr/bin/true"


def test_settings_paths_resolve_to_the_venv_layout_of_this_platform():
    got = launch.resolve(r"envs\brain\Scripts\python.exe")
    want = r"envs\brain\Scripts\python.exe" if os.name == "nt" else "envs/brain/bin/python"
    assert got == launch.ROOT / want


@posix_only
def test_windows_style_variables_expand_on_macos(monkeypatch, tmp_path):
    monkeypatch.setenv("OA_SPOT", str(tmp_path / "spot"))
    monkeypatch.delenv("OA_UNSET", raising=False)
    assert POSIX.expand_vars("%OA_SPOT%/bin/x") == f"{tmp_path}/spot/bin/x"
    assert POSIX.expand_vars("$OA_SPOT/bin/x") == f"{tmp_path}/spot/bin/x"
    assert POSIX.expand_vars("%OA_UNSET%/x") == "%OA_UNSET%/x"              # left as written, like Windows
    assert POSIX.expand_vars("100%") == "100%"


@posix_only
def test_an_unset_localappdata_is_the_macs_application_support_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(launch.sys, "platform", "darwin")
    assert POSIX.expand_vars("%LOCALAPPDATA%/hermes") == f"{tmp_path}/Library/Application Support/hermes"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Set"))
    assert POSIX.expand_vars("%LOCALAPPDATA%/hermes") == f"{tmp_path}/Set/hermes"


@pytest.mark.parametrize("value, command", [
    ("%OA_PARITY%/hermes/bin/hermes.exe", True), ("%OA_PARITY%/hermes", False), ("$OA_PARITY/x", False),
    ("%LOCALAPPDATA%/hermes/bin/hermes", True), ("Nanomuse/data", False), ("hermes", True),
    ("C:/OpenAmika/Nanomuse/data", False), ("--home=%OA_PARITY%", True),
])
def test_the_brain_starts_what_the_launcher_starts(monkeypatch, tmp_path, value, command):
    """launch.launch_path and f_tools.launch_path are one rule in two processes: the launcher starts a helper first,
    the brain restarts it."""
    monkeypatch.setenv("OA_PARITY", str(tmp_path / "Parity Home"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert launch.ROOT == f_tools._OPENAMIKA
    assert f_tools.launch_path(value, command=command) == launch.launch_path(value, command=command)
    assert f_tools.expand_vars(value) == launch.HOST.expand_vars(value)


@posix_only
def test_hermes_is_found_in_its_macos_home(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delenv("API_SERVER_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    entry = {"env": {"HERMES_URL": "http://127.0.0.1:9", "HERMES_API_KEY": "fedcba9876543210fedcba9876543210"}}
    assert launch.hermes_checks(entry, None) == []                         # no Hermes installed: nothing to compare
    (tmp_path / ".hermes").mkdir()
    (tmp_path / ".hermes" / ".env").write_text("API_SERVER_KEY=0123456789abcdef0123456789abcdef\n", "utf-8")
    level, name, detail = launch.hermes_checks(entry, None)[0]
    assert (level, name) == ("warn", "hermes key") and "differs" in detail and ".hermes" in detail


# ── processes, ports, stopping: for real on macOS ──

def sleeper(*args, cwd=None, script="import time; time.sleep(60)", **kwargs):
    """A Python process that sleeps, with `args` on its command line after -c."""
    return subprocess.Popen([sys.executable, "-c", script, *args], cwd=cwd, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)


def gone(pid, wait=5.0):
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        try:
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return True
        except ChildProcessError:
            pass
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.05)
    return False


@posix_only
def test_processes_lists_each_with_its_resolved_executable_and_command_line():
    proc = sleeper("marker-for-the-process-list")
    try:
        mine = next(p for p in launch.list_processes() if p["pid"] == proc.pid)
        assert mine["ppid"] == os.getpid() and "marker-for-the-process-list" in mine["cmd"]
        assert mine["exe"] == str(Path(sys.executable).resolve()) and mine["name"].lower().startswith("python")
    finally:
        proc.kill()
        proc.wait()


@posix_only
def test_listeners_name_the_process_that_holds_a_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        assert launch.listeners().get(port) == os.getpid()


@posix_only
def test_a_service_runs_in_its_own_session_so_ctrl_c_reaches_only_the_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "LOGS", tmp_path)
    svc = launch.Service("sleeper", [sys.executable, "-c", "import time; time.sleep(60)"], log=tmp_path / "s.log")
    svc.start()
    try:
        assert svc.state == "starting" and os.getsid(svc.proc.pid) == svc.proc.pid != os.getsid(0)
    finally:
        svc.proc.kill()
        svc.proc.wait()


@posix_only
def test_kill_tree_stops_the_process_and_its_children_and_forces_one_that_ignores_sigterm(monkeypatch):
    monkeypatch.setattr(launch.PosixHost, "TERM_GRACE_S", 0.5)
    stubborn = ("import signal, subprocess, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                "print(child.pid, flush=True); time.sleep(60)")
    parent = subprocess.Popen([sys.executable, "-c", stubborn], stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())
    launch.kill_tree(parent.pid)
    assert gone(parent.pid) and gone(child)


@posix_only
def test_grace_stops_this_folders_relative_launcher_and_leaves_another_folders_alone(tmp_path, monkeypatch):
    """A launcher run as `python launch.py` from this folder is this install's; the same Python running another
    folder's relative launch.py is not, and neither is anything unrelated (macOS knows each process's folder)."""
    mine, other = tmp_path / "mine", tmp_path / "other"
    for folder in (mine, other):
        folder.mkdir()
        (folder / "launch.py").write_text("import time\ntime.sleep(60)\n", "utf-8")
    monkeypatch.setattr(launch, "ROOT", mine.resolve())
    monkeypatch.setattr(launch, "INSTANCE", tmp_path / "instance.json")
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    stopped = []
    monkeypatch.setattr(launch, "kill_tree", stopped.append)
    ours = subprocess.Popen([sys.executable, "launch.py"], cwd=mine)
    theirs = subprocess.Popen([sys.executable, "launch.py"], cwd=other)
    core = sleeper(str(mine.resolve() / "brain" / "webui.py"))
    try:
        time.sleep(0.5)
        victims = launch.grace_cleanup(launch.list_processes())
        assert victims.get(ours.pid) == "launcher" and victims.get(core.pid) == "core"
        assert theirs.pid not in victims and set(stopped) == set(victims)
    finally:
        for proc in (ours, theirs, core):
            proc.kill()
            proc.wait()


@posix_only
def test_closing_the_window_stops_what_was_started_here(tmp_path):
    """SIGHUP (the Terminal window closes) and SIGTERM (Stop_OpenAmika.command): the handler stops the services and
    the launcher exits, as Windows's console close handler does."""
    marker = tmp_path / "stopped"
    for signum in (signal.SIGHUP, signal.SIGTERM):
        code = textwrap.dedent(f"""
            import importlib.util, os, signal, time
            spec = importlib.util.spec_from_file_location('l', {str(ROOT / 'launch.py')!r})
            launch = importlib.util.module_from_spec(spec); spec.loader.exec_module(launch)
            launch.HOST.on_close(lambda: open({str(marker)!r}, 'w').write('{signum}'))
            print('ready', flush=True)
            time.sleep(30)
        """)
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        assert proc.stdout.readline().strip() == "ready"
        proc.send_signal(signum)
        assert proc.wait(timeout=10) == 128 + signum
        assert marker.read_text() == str(int(signum))


@posix_only
def test_stop_names_what_it_stopped_and_leaves_another_folders_port_holder(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(launch, "INSTANCE", tmp_path / "instance.json")
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    core = sleeper(str(tmp_path.resolve() / "speech" / "api.py"))
    real_kill = launch.kill_tree
    monkeypatch.setattr(launch, "kill_tree", lambda pid: real_kill(pid) if pid == core.pid else None)   # only ours
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        lines = []
        try:
            assert launch.stop_instance({"chat_port": port}, out=lines.append) == 0
            assert gone(core.pid)
        finally:
            core.kill()
            core.wait()
    assert f"Stopping PID {core.pid}: core" in lines and "OpenAmika stop complete. Processes stopped: 1" in lines
    assert any(f"Port {port} is held by pid {os.getpid()}" in line and "left alone" in line for line in lines)


def test_a_relative_launcher_is_taken_from_its_folder_when_the_platform_knows_it():
    own = os.path.normcase(str(ROOT / "launch.py"))
    assert launch.launcher_target("python launch.py") == ""                          # Windows: folder unknown
    assert launch.launcher_target("python launch.py --pet", str(ROOT)) == own        # macOS: its working folder
    assert launch.launcher_target("python launch.py", "") == "?"                     # unreadable: nobody's


@pytest.mark.skipif(sys.platform != "darwin" or os.uname().machine != "arm64", reason="an Apple Silicon Mac's GPU")
def test_an_apple_silicon_gpu_is_the_macs_unified_memory():
    memsize = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    (gpu,) = POSIX.gpus()
    assert gpu["unified"] is True and gpu["total_mb"] == memsize >> 20
    assert gpu["name"].startswith("Apple") and gpu["name"].endswith(" GPU") and gpu["driver"].startswith("Metal")
