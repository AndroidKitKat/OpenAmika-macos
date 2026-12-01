"""Her desktop pet window: pet.py's plain helpers (address, geometry, zoom), launch.py --pet (the pre-flight line, the
pet window row, who stops it) and what ships with it.

Offline; imports pet.py and launch.py without running them, and never opens a window (pywebview is not needed).
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pet = _load("openamika_pet", ROOT / "pet.py")
launch = _load("openamika_launch_for_pet", ROOT / "launch.py")


class AddressTests(unittest.TestCase):
    def test_chat_url_from_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text("﻿" + json.dumps({"chat_port": 53010}), "utf-8")      # a BOM, as Notepad saves it
            self.assertEqual(pet.chat_url(path), "http://localhost:53010")
            path.write_text("{not json", "utf-8")
            self.assertEqual(pet.chat_url(path), "http://localhost:53000")
            self.assertEqual(pet.chat_url(Path(tmp) / "missing.json"), "http://localhost:53000")

    def test_pet_url(self):
        self.assertEqual(pet.pet_url("http://localhost:53000/"), "http://localhost:53000/use?pet=1")

    def test_the_microphone_goes_to_her_own_page_only(self):
        base = "http://localhost:53000"
        self.assertTrue(pet.same_origin("http://localhost:53000/use?pet=1", base))
        self.assertFalse(pet.same_origin("http://localhost:53001/use", base))
        self.assertFalse(pet.same_origin("https://localhost:53000/use", base))
        self.assertFalse(pet.same_origin("http://127.0.0.1:53000/use", base))
        self.assertFalse(pet.same_origin("http://evil.example/use", base))
        self.assertFalse(pet.same_origin("not a url", base))


class ServerCheckTests(unittest.TestCase):
    """Is her page up? "localhost" costs a Python client two seconds per request on Windows when she listens on IPv4
    only (it tries ::1 first), so the window asks the number first."""

    def ask(self, base, up):
        asked = []

        class Answer:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        def urlopen(url, timeout=None):
            asked.append(url)
            if url not in up:
                raise OSError("refused")
            return Answer()

        with mock.patch.object(pet, "urlopen", urlopen):
            return pet.reachable(base), asked

    def test_localhost_is_asked_by_number_first(self):
        self.assertEqual(self.ask("http://localhost:53000", {"http://127.0.0.1:53000/health"}),
                         (True, ["http://127.0.0.1:53000/health"]))
        self.assertEqual(self.ask("http://localhost/", {"http://127.0.0.1/health"}), (True, ["http://127.0.0.1/health"]))

    def test_the_name_is_still_asked_when_the_number_does_not_answer(self):
        self.assertEqual(self.ask("http://localhost:53000", {"http://localhost:53000/health"}),
                         (True, ["http://127.0.0.1:53000/health", "http://localhost:53000/health"]))

    def test_another_address_is_asked_as_given(self):
        self.assertEqual(self.ask("http://127.0.0.1:53010/", {"http://127.0.0.1:53010/health"}),
                         (True, ["http://127.0.0.1:53010/health"]))
        self.assertEqual(self.ask("http://my-pc.tail1234.ts.net", set()), (False, ["http://my-pc.tail1234.ts.net/health"]))

    def test_nobody_answers(self):
        self.assertEqual(self.ask("http://localhost:53000", set()),
                         (False, ["http://127.0.0.1:53000/health", "http://localhost:53000/health"]))
        self.assertFalse(pet.reachable("http://[half"))


class GeometryTests(unittest.TestCase):
    def test_round_trip_and_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pet-window" / "window.json"
            self.assertIsNone(pet.load_geometry(path))
            pet.save_geometry(path, {"x": -1200, "y": 40, "width": 320, "height": 560})
            self.assertEqual(pet.load_geometry(path), {"x": -1200, "y": 40, "width": 320, "height": 560})
            for bad in ({"x": 1, "y": 2, "width": 20, "height": 560}, {"x": 1, "y": 2, "width": 320},
                        {"x": "a", "y": 2, "width": 320, "height": 560}):
                path.write_text(json.dumps(bad), "utf-8")
                self.assertIsNone(pet.load_geometry(path), bad)

    def test_saver_writes_after_moves_and_on_flush(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "window.json"
            saver = pet.GeometrySaver(path, {"x": None, "y": None, "width": 320, "height": 560}, delay=60)
            saver.resized(330, 570)
            saver.flush()
            self.assertFalse(path.exists())              # no position yet (the window was centred by pywebview)
            saver.moved(100, 200)
            saver.flush()
            saver.timer.cancel()
            self.assertEqual(json.loads(path.read_text("utf-8")), {"x": 100, "y": 200, "width": 330, "height": 570})

    def test_zoom_keeps_her_feet_where_they_are(self):
        left, top, width, height = pet.zoomed((1000, 400, 320, 560), 1.25, (160, 240), 1400)
        self.assertEqual((width, height), (400, 700))
        self.assertEqual(top + height, 400 + 560)                    # same bottom edge
        self.assertEqual(left + width // 2, 1000 + 320 // 2)         # same centre line

    def test_zoom_limits(self):
        self.assertEqual(pet.zoomed((0, 0, 320, 560), 10, (160, 240), 1120)[3], 1120)    # the screen's height
        small = pet.zoomed((0, 0, 320, 560), 0.01, (160, 240), 1120)
        self.assertEqual(small[2:], (160, 280))                    # the narrower limit wins, the aspect stays


class LaunchPetTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform in ("win32", "darwin"), "her desktop window is for Windows and macOS")
    def test_pet_check_names_the_install_command(self):
        if sys.platform == "win32":                  # pywebview in the launcher's Python
            with mock.patch.object(launch.importlib.util, "find_spec", return_value=None):
                level, detail = launch.pet_check()
            self.assertEqual(level, "err")
            self.assertIn("-m pip install -r " + os.path.join("brain", "requirements-pet.txt"), detail)
            self.assertIn("browser", detail)
            with mock.patch.object(launch.importlib.util, "find_spec", return_value=object()):
                self.assertEqual(launch.pet_check()[0], "ok")
            return
        with tempfile.TemporaryDirectory() as tmp:   # macOS: her native window, built in this folder
            with mock.patch.object(launch, "ROOT", Path(tmp)):
                level, detail = launch.pet_check()
            self.assertEqual(level, "err")
            self.assertIn(os.path.join("app-macos", "build.py"), detail)
            self.assertIn("browser", detail)
            with mock.patch.object(launch, "ROOT", Path(tmp)), \
                    mock.patch.dict(launch.os.environ, {"OPENAMIKA_APP": str(ROOT / "pet.py")}):
                self.assertEqual(launch.pet_check()[0], "ok")       # the app that runs this launcher is her window
            host = Path(tmp) / "envs" / "app" / "OpenAmika.app" / "Contents" / "MacOS" / "OpenAmika"
            host.parent.mkdir(parents=True)
            host.write_bytes(b"")
            with mock.patch.object(launch, "ROOT", Path(tmp)):
                self.assertEqual(launch.pet_check()[0], "ok")

    def test_elsewhere_the_page_opens_in_the_browser(self):
        with mock.patch.object(launch.sys, "platform", "linux"), mock.patch.object(launch.os, "name", "posix"):
            level, detail = launch.pet_check()
        self.assertEqual(level, "err")
        self.assertIn("browser", detail)

    def test_the_row_follows_the_window(self):
        window = launch.PetWindow("http://localhost:53000")
        self.assertEqual(window.cmd[-3:], [str(ROOT / "pet.py"), "--url", "http://localhost:53000"])
        self.assertEqual(window.cmd[0], sys.executable)
        self.assertEqual(window.light(0)[1], "off")                 # before speech is up: waiting, not a failure
        window.proc, window.state, window.started_by_me = SimpleNamespace(poll=lambda: None), "starting", True
        window.poll()
        self.assertEqual(window.state, "up")
        window.proc = SimpleNamespace(poll=lambda: 0, returncode=0)        # closed with its button
        window.poll()
        self.assertEqual(window.state, "off")
        self.assertIn("pet.py", window.detail)
        window.proc, window.state = SimpleNamespace(poll=lambda: 3, returncode=3), "up"
        window.poll()
        self.assertEqual(window.state, "failed")

    def test_page_opener_opens_the_pet_instead_of_the_browser(self):
        opened = []
        page = launch.PageOpener("http://localhost:53000", SimpleNamespace(state="up"), opener=opened.append)
        self.assertTrue(page.check())
        self.assertEqual(opened, ["http://localhost:53000"])

    def test_stopped_with_the_rest(self):
        self.assertIn("pet.py", launch.CORE_SCRIPTS)                # grace cleanup of an earlier instance
        stop = (ROOT / "Stop_OpenAmika.ps1").read_text("utf-8-sig")
        self.assertIn("(Join-Path $root 'pet.py')", stop)

    def test_her_window_is_this_folders_but_the_app_that_starts_her_is_not(self):
        # on macOS her window is the app's executable in pet mode; the app itself runs this launcher and must never
        # be taken for a part of her by the grace cleanup or --stop
        app = str(ROOT / "envs" / "app" / "OpenAmika.app" / "Contents" / "MacOS" / "OpenAmika")
        procs = [{"pid": 11, "ppid": 1, "name": "OpenAmika", "exe": app, "cmd": app + " pet --url http://localhost:1"},
                 {"pid": 12, "ppid": 1, "name": "OpenAmika", "exe": app, "cmd": app}]
        with mock.patch.object(launch, "INSTANCE", ROOT / "logs" / "no-such-instance.json"):
            self.assertEqual(launch.own_pids(procs), {11})


class NativeHandOverTests(unittest.TestCase):
    """macOS: pet.py hands its process over to her native window, the OpenAmika app's pet mode (app-macos/), with
    its own options."""

    def args(self, *argv):
        with mock.patch.object(pet, "become", side_effect=SystemExit("became")) as become, \
                mock.patch.object(pet, "reachable", return_value=True), \
                mock.patch.object(pet, "HOST", ROOT / "pet.py"):        # a file that exists stands in for the app
            with self.assertRaises(SystemExit):
                pet.open_native(pet.main.__globals__["argparse"].Namespace(**self.namespace(*argv)))
        return become.call_args.args[0]

    @staticmethod
    def namespace(*argv):
        parsed = {"url": None, "debug": False, "power": False, "mic": False, "voice_output": None, "close_with": None}
        parsed.update(dict(argv))
        return parsed

    def test_her_options_and_what_only_pet_py_knows(self):
        command = self.args(("url", "http://localhost:53010"), ("power", True), ("mic", True),
                            ("voice_output", False), ("close_with", 4242))
        self.assertEqual(command, [str(ROOT / "pet.py"), "pet", "--url", "http://localhost:53010", "--root", str(ROOT),
                                   "--instance", pet.instance_name(), "--power", "--mic", "--no-voice-output",
                                   "--close-with", "4242"])
        self.assertEqual(self.args(("url", "http://localhost:53010/"), ("debug", True))[-1], "--debug")
        self.assertNotIn("--power", self.args(("url", "http://x:1")))   # nothing is handed over that was not on

    def test_not_built_yet_says_how(self):
        with mock.patch.object(pet, "HOST", ROOT / "envs" / "no-such-app"), mock.patch("sys.stderr") as err:
            self.assertEqual(pet.open_native(pet.main.__globals__["argparse"].Namespace(**self.namespace())), 2)
        said = "".join(call.args[0] for call in err.write.call_args_list)
        self.assertIn(os.path.join("app-macos", "build.py"), said)
        self.assertIn("browser", said)

    def test_the_app_that_started_her_is_her_window(self):
        # OpenAmika.app passes its own executable down to everything it starts: wherever the app was copied, her pet
        # window is that app, so macOS asks one app for the microphone
        with mock.patch.dict(pet.os.environ, {pet.APP_ENV: str(ROOT / "launch.py")}):
            self.assertEqual(self.args(("url", "http://x:1"))[:2], [str(ROOT / "launch.py"), "pet"])
        with mock.patch.dict(pet.os.environ, {pet.APP_ENV: str(ROOT / "envs" / "no-such-app")}):
            self.assertEqual(self.args(("url", "http://x:1"))[0], str(ROOT / "pet.py"))   # gone: the one built here

    def test_nobody_answers(self):
        with mock.patch.object(pet, "HOST", ROOT / "pet.py"), mock.patch.object(pet, "reachable", return_value=False), \
                mock.patch.object(pet, "become") as become, mock.patch("sys.stderr"):
            self.assertEqual(pet.open_native(pet.main.__globals__["argparse"].Namespace(**self.namespace())), 1)
        become.assert_not_called()

    @unittest.skipUnless(sys.platform == "darwin", "posix_spawn's exec and responsibility flags are macOS's")
    def test_the_launcher_keeps_watching_the_same_process(self):
        # the launcher and the gateway hold the pid they started: her window must be that process, with its output
        script = ("import importlib.util, os, sys; spec = importlib.util.spec_from_file_location('p', sys.argv[1]); "
                  "pet = importlib.util.module_from_spec(spec); spec.loader.exec_module(pet); "
                  "print(os.getpid(), flush=True); pet.become(['/bin/sh', '-c', 'echo $$'])")
        out = subprocess.run([sys.executable, "-c", script, str(ROOT / "pet.py")], capture_output=True, text=True,
                             timeout=60)
        first, second = out.stdout.split()
        self.assertEqual(first, second)
        self.assertNotIn("did not take over", out.stderr)                   # the disclaiming exec, not the fallback


class ShippedTests(unittest.TestCase):
    def test_requirements_are_optional_and_windows_only(self):
        lines = [ln for ln in (ROOT / "brain" / "requirements-pet.txt").read_text("utf-8").splitlines()
                 if ln and not ln.startswith("#")]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("pywebview"))
        self.assertIn('sys_platform == "win32"', lines[0])
        self.assertNotIn("pywebview", (ROOT / "brain" / "requirements.txt").read_text("utf-8"))

    def test_start_script_passes_pet(self):
        bat = (ROOT / "Start_OpenAmika_Pet.bat").read_text("utf-8")
        self.assertIn('call "%~dp0Start_OpenAmika.bat" --pet', bat)

    def test_the_page_turns_into_the_pet_before_its_first_paint(self):
        html = (ROOT / "ui" / "use.html").read_text("utf-8")
        head = html[:html.index("</head>")]
        self.assertIn('classList.add("pet")', head)
        use = (ROOT / "ui" / "use.js").read_text("utf-8")
        for needle in ('const PET = document.documentElement.classList.contains("pet")', "fixed: PET",
                       "if (!PET) firstRun()", 'host("zoom"', "pywebview-drag-region"):
            self.assertIn(needle, use)
        js = pet.PetApi("http://localhost:53000")
        for name in ("zoom", "full_page", "close", "handover"):      # what use.js calls on window.pywebview.api
            self.assertTrue(callable(getattr(js, name)))
        self.assertFalse([n for n in vars(js) if not n.startswith("_")])   # nothing else is exposed to the page


if __name__ == "__main__":
    unittest.main()
