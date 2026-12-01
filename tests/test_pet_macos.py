"""Her native desktop window on macOS (the OpenAmika app in pet mode: app-macos/, envs/app/OpenAmika.app), run for
real against a stand-in page.

Each test opens her window for a few seconds (borderless and see-through: a small pink shape at the bottom right of the
screen), with a flag name and a folder of its own, so a window of hers that is open meanwhile is not touched. The page
is a stand-in for /use?pet=1 that uses the bridge the way ui/use.js does and reports what it saw. Skipped where the app
is not built (python3 app-macos/build.py) and on other systems.
"""
import http.server
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pet = _load("openamika_pet_for_macos", ROOT / "pet.py")
pw = _load("openamika_pet_window_for_macos", ROOT / "speech" / "pet_window.py")

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><style>
html, body { margin: 0; height: 100%; background: transparent; overflow: hidden; }
#her { position: absolute; left: 30%; top: 30%; width: 40%; height: 60%; border-radius: 50%; background: #e98ac0; }
</style></head><body><div id="her" class="pywebview-drag-region"></div><script>
const report = (what) => fetch("/report", {method: "POST", body: JSON.stringify(what)});
const takeOver = async () => {
  const api = window.pywebview.api;
  const first = await api.handover(), again = await api.handover();
  const devices = await navigator.mediaDevices.enumerateDevices();
  report({names: Object.keys(api).sort(), first, again, secure: window.isSecureContext,
          media: !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
          named: devices.filter((device) => device.label).length});
  if (CLOSE) api.close();
};
if (window.pywebview && window.pywebview.api) takeOver(); else window.addEventListener("pywebviewready", takeOver);
</script></body></html>"""


class StandIn(http.server.ThreadingHTTPServer):
    """/health, /use (the page above; close_page: it closes its window after the hand-over) and /report (what the
    page saw)."""

    def __init__(self):
        self.reports, self.close_page = [], False
        super().__init__(("127.0.0.1", 0), Handler)            # a free port: never one of hers
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        close = b"true" if self.server.close_page else b"false"
        body = b"ok" if self.path.startswith("/health") else PAGE.replace(b"CLOSE", close)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain" if body == b"ok" else "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.server.reports.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *_):
        pass


def until(condition, seconds=20.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


@unittest.skipUnless(sys.platform == "darwin" and pet.HOST.is_file(), "her native window is built on macOS only")
class NativeWindowTests(unittest.TestCase):
    def setUp(self):
        self.server = StandIn()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory(prefix="pet-macos-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.name = r"Local\OpenAmika-pet-test-" + uuid.uuid4().hex[:16]
        for flag in (self.name, self.name + pw.READY):
            self.addCleanup(pw.flag_path(flag).unlink, missing_ok=True)

    def open(self, *options, url=None, env=None):
        command = [str(pet.HOST), "pet", "--url", url or self.server.base, "--root", str(self.root), "--instance", self.name,
                   *options]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                env={**os.environ, **(env or {})})
        self.addCleanup(lambda: proc.poll() is None and (proc.kill(), proc.wait(10)))
        return proc

    def test_she_opens_takes_over_once_and_comes_back(self):
        window = self.open("--power", "--voice-output")
        self.assertTrue(until(lambda: pw.running(self.name + pw.READY)), "her page asked for its hand-over")
        self.assertTrue(pw.running(self.name))
        self.assertTrue(until(lambda: self.server.reports))  # sent after her page has listed the devices
        report = self.server.reports[0]
        self.assertEqual(report["names"], ["close", "full_page", "handover", "handover_done", "zoom"])
        self.assertEqual(report["first"], {"power": True, "mic": False, "voice_output": True})
        self.assertEqual(report["again"], {"power": False, "mic": False, "voice_output": True})   # a reload starts nothing
        self.assertTrue(report["secure"])                    # http on this PC is a secure context for getUserMedia
        self.assertTrue(report["media"])                     # the app's microphone usage description is there

        second = self.open()                                 # one window, never two
        self.assertEqual(second.wait(20), 0)
        self.assertIn("already open", second.stderr.read())

        self.assertEqual(pw.close(self.name, wait=20), {"ok": True, "was_running": True})   # "Bring her back here"
        self.assertEqual(window.wait(20), 0)
        self.assertFalse(pw.running(self.name))
        self.assertFalse(pw.running(self.name + pw.READY))  # nothing stale after she has gone
        saved = json.loads((self.root / "logs" / "pet-window" / "window.json").read_text("utf-8"))
        self.assertEqual((saved["width"], saved["height"]), (320, 560))

    def test_her_place_is_kept(self):
        geometry = self.root / "logs" / "pet-window" / "window.json"
        geometry.parent.mkdir(parents=True)
        geometry.write_text(json.dumps({"x": 200, "y": 150, "width": 300, "height": 500}), "utf-8")
        window = self.open()
        self.assertTrue(until(lambda: pw.running(self.name + pw.READY)))
        self.assertTrue(pw.close(self.name, wait=20)["ok"])
        self.assertEqual(window.wait(20), 0)
        self.assertEqual(json.loads(geometry.read_text("utf-8")), {"x": 200, "y": 150, "width": 300, "height": 500})

    def test_her_page_closes_her(self):
        self.server.close_page = True                        # the page calls close() after its hand-over
        window = self.open()
        self.assertEqual(window.wait(30), 0)
        self.assertFalse(pw.running(self.name))

    def test_audio_waits_for_her_page_to_confirm(self):
        window = self.open(env={"AMIKA_PET_AUDIO": json.dumps({"mic": "", "speaker": ""})})
        self.assertTrue(until(lambda: self.server.reports))
        self.assertEqual(self.server.reports[0]["first"]["audio"], {"mic": "", "speaker": ""})
        self.assertNotIn("audio_error", self.server.reports[0]["first"])   # the system default needs no names
        time.sleep(0.5)
        self.assertFalse(pw.running(self.name + pw.READY))  # no handover_done() yet: not ready
        self.assertTrue(pw.close(self.name, wait=20)["ok"])
        self.assertEqual(window.wait(20), 0)

    def test_a_named_device_is_listed_by_name_or_the_handover_says_why_not(self):
        """WebKit names no device until her page has captured once. A hand-over that names one makes her page capture
        the microphone once first, so it can find the device by its label; when macOS does not let her (asked and not
        answered within 15 s, as on a locked screen, or refused), the hand-over carries the reason and her page closes
        the window. Which of the two happens depends on this Mac's microphone permission for OpenAmika."""
        audio = {"mic": "MacBook Air Microphone", "speaker": ""}
        window = self.open("--mic", env={"AMIKA_PET_AUDIO": json.dumps(audio)})
        started = time.monotonic()
        self.assertTrue(until(lambda: self.server.reports, seconds=40))
        report = self.server.reports[0]
        self.assertEqual(report["first"]["audio"], audio)
        error = report["first"].get("audio_error")
        if error is None:
            self.assertGreater(report["named"], 0)             # every device by name: her page can match the label
        else:
            self.assertEqual(report["named"], 0)
            self.assertIn("System Settings > Privacy & Security > Microphone", error)
            self.assertLess(time.monotonic() - started, 25)     # within the gateway's 25 s wait for the hand-over
        self.assertFalse(pw.running(self.name + pw.READY))
        self.assertTrue(pw.close(self.name, wait=20)["ok"])
        self.assertEqual(window.wait(20), 0)

    def test_she_goes_with_the_server_that_opened_her(self):
        server = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        self.addCleanup(server.kill)
        window = self.open("--close-with", str(server.pid))
        self.assertTrue(until(lambda: pw.running(self.name)))
        time.sleep(0.5)
        self.assertIsNone(window.poll())                     # the server lives: so does her window
        server.stdin.close()
        server.wait(20)
        self.assertEqual(window.wait(20), 0)

    def test_a_page_that_does_not_load_is_a_failure(self):
        with socket.socket() as probe:                       # a port nobody listens on
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        window = self.open(url=f"http://127.0.0.1:{port}")
        self.assertEqual(window.wait(30), 1)
        self.assertIn("could not be loaded", window.stderr.read())
        self.assertFalse(pw.running(self.name))

    def test_bad_options(self):
        bad = subprocess.run([str(pet.HOST), "pet", "--url", self.server.base], capture_output=True, text=True, timeout=20)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("usage", bad.stderr)


if __name__ == "__main__":
    unittest.main()
