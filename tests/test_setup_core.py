"""scripts/setup_core.py: the decisions it makes and the files it writes, without installing anything. Offline."""
import contextlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("setup_core", ROOT / "scripts" / "setup_core.py")
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)


@pytest.fixture()
def checkout(tmp_path, monkeypatch):
    """setup_core.py looking at an empty checkout (the shipped templates only)."""
    for rel in ("settings.example.json", ".env.example"):
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    (tmp_path / "brain").mkdir()
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(core, "ENVS", tmp_path / "envs")
    monkeypatch.setattr(core, "swift_found", lambda: False)      # never builds her pet window from a test on a Mac
    core.ROWS.clear()
    return tmp_path


def rows():
    return {name: (mark.strip(), detail) for mark, name, detail in core.ROWS}


def test_gpu_line_parsing():
    assert core.parse_gpu("NVIDIA GeForce RTX 5080, 16303\n") == ("NVIDIA GeForce RTX 5080", 16303)
    assert core.parse_gpu("NVIDIA GeForce RTX 3060, 12288\nNVIDIA GeForce GT 710, 2048\n") == ("NVIDIA GeForce RTX 3060", 12288)
    assert core.parse_gpu("") is None and core.parse_gpu("No devices were found") is None


def test_a_gpu_that_shares_the_system_memory_is_a_gpu(tmp_path, monkeypatch):
    """A DGX Spark's GB10 has no memory of its own to report: nvidia-smi answers [N/A]. It used to be read as "no
    NVIDIA GPU", and setup installed the CPU builds. Its size is the machine's RAM."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       127540704 kB\nMemFree:        20512340 kB\n", encoding="ascii")
    assert core.system_ram_mib(meminfo) == 124551
    assert core.system_ram_mib(tmp_path / "absent") == 0
    monkeypatch.setattr(core, "system_ram_mib", lambda: 124551)
    gpu = core.parse_gpu("NVIDIA GB10, [N/A]\n")
    assert gpu == ("NVIDIA GB10", 124551)
    assert core.vision_wanted("auto", "cuda", gpu)[0] is True
    # where the system's memory cannot be read this way (Windows, macOS) the line stays what it was: no GPU found,
    # never "a GPU with 0 GB" that would bring the CUDA builds; and a later line with a size is still taken
    monkeypatch.setattr(core, "system_ram_mib", lambda: 0)
    assert core.parse_gpu("NVIDIA GB10, [N/A]\n") is None
    assert core.parse_gpu("Some GPU, [N/A]\nNVIDIA GeForce RTX 5090, 32607\n") == ("NVIDIA GeForce RTX 5090", 32607)


def test_her_eyes_need_a_16_gb_card_unless_asked():
    big, small = ("RTX 5080", 16303), ("RTX 4070", 12282)
    assert core.vision_wanted("auto", "cuda", big)[0] is True
    on, why = core.vision_wanted("auto", "cuda", small)
    assert on is False and "--vision on" in why and "12 GB" in why
    assert core.vision_wanted("auto", "cpu", None)[0] is False
    assert core.vision_wanted("on", "cuda", small)[0] is True
    assert core.vision_wanted("off", "cuda", big) == (False, "skipped (--vision off)")


# ---- where her ears, memory and eyes run: an NVIDIA GPU, else Apple Silicon (Metal), else the CPU -----------------
def apple_silicon(monkeypatch, chip="Apple M1", mib=16384, machine="arm64"):
    """This process on a Mac with that chip and memory, its Python built for `machine`."""
    monkeypatch.setattr(core, "IS_MAC", True)
    monkeypatch.setattr(core, "IS_WIN", False)
    monkeypatch.setattr(core.platform, "machine", lambda: machine)
    values = {"hw.memsize": str(mib << 20), "machdep.cpu.brand_string": chip}
    monkeypatch.setattr(core.base, "sysctl", lambda name: values.get(name, ""))


def test_the_device_is_cuda_then_metal_then_the_cpu(monkeypatch):
    nvidia = ("NVIDIA GeForce RTX 5080", 16303)
    monkeypatch.setattr(core, "gpu_info", lambda: nvidia)
    apple_silicon(monkeypatch)
    assert core.find_device(cpu=False) == ("cuda", nvidia)                 # an eGPU-era Mac or a PC: CUDA first
    monkeypatch.setattr(core, "gpu_info", lambda: None)
    assert core.find_device(cpu=False) == ("mps", ("Apple M1", 16384))
    assert core.find_device(cpu=True) == ("cpu", None)                     # --cpu: the CPU whatever is there
    apple_silicon(monkeypatch, machine="x86_64")                           # a Python under Rosetta: no Metal torch
    assert core.find_device(cpu=False) == ("cpu", None)
    monkeypatch.setattr(core, "IS_MAC", False)
    assert core.find_device(cpu=False) == ("cpu", None)


def test_a_16_gb_mac_gets_her_eyes_and_an_8_gb_one_is_told_why_not():
    assert core.vision_wanted("auto", "mps", ("Apple M1", 16384)) == (True, "Apple M1 has 16 GB")
    on, why = core.vision_wanted("auto", "mps", ("Apple M2", 8192))
    assert on is False and "8 GB" in why and "--vision on" in why
    assert core.vision_wanted("on", "mps", ("Apple M2", 8192)) == (True, "--vision on")


@pytest.mark.parametrize("device, speech, embedder, vision", [
    ("cuda", "cuda:0", {"device": "cuda", "dtype": "fp16"}, "cuda"),
    ("mps", "mlx", {"device": "mps", "dtype": "fp16"}, "mlx"),          # ears and eyes: MLX, Apple's own
    ("cpu", "cpu", {"device": "cpu", "dtype": "fp32"}, "cpu"),
])
def test_settings_name_the_device_of_each_service(checkout, device, speech, embedder, vision):
    cfg = core.settings_from_example(device, vision_on=True)
    assert cfg["speech_device"] == speech and cfg["vision"]["device"] == vision
    assert {k: cfg["embedder"][k] for k in embedder} == embedder


@pytest.mark.parametrize("is_mac, device, index, version", [
    (False, "cuda", ["--index-url", "https://download.pytorch.org/whl/cu128"], "2.10.0+cu128"),
    (False, "cpu", ["--index-url", "https://download.pytorch.org/whl/cpu"], "2.10.0+cpu"),
    (True, "mps", [], "2.10.0"),             # PyPI's arm64 wheel carries Metal; the PyTorch index has no +mps build
    (True, "cpu", [], "2.10.0"),             # the same wheel: macOS has no CPU-only build
])
def test_torch_comes_from_the_build_for_this_platform(tmp_path, monkeypatch, is_mac, device, index, version):
    monkeypatch.setattr(core, "IS_MAC", is_mac)
    monkeypatch.setattr(core, "probe", lambda vpy, modules: {"ok": {}, "bad": {}, "broken": {}})
    calls = []
    monkeypatch.setattr(core.base, "pip", lambda vpy, *args: calls.append(list(args)))
    cons = core.ensure_torch(tmp_path / "python", tmp_path, ("torch", "torchaudio"), device, reinstall=False)
    assert calls == [index + [f"torch=={version}", f"torchaudio=={version}"]]
    assert cons.read_text("utf-8") == f"torch=={version}\ntorchaudio=={version}\n"


def test_a_mac_torch_already_in_place_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "IS_MAC", True)
    have = {"torch": "2.10.0", "torchvision": "0.25.0", "_cuda": "", "_mps_ok": True}
    monkeypatch.setattr(core, "probe", lambda vpy, modules: {"ok": have, "bad": {}, "broken": {}})
    monkeypatch.setattr(core.base, "pip", lambda vpy, *args: pytest.fail(f"pip ran: {args}"))
    core.ensure_torch(tmp_path / "python", tmp_path, ("torch", "torchvision"), "mps", reinstall=False)


@pytest.mark.parametrize("mps_ok", [True, False])
def test_an_environment_for_metal_needs_a_torch_that_sees_it(checkout, monkeypatch, mps_ok):
    make_envs(checkout, "embed")
    vpy = core.env_python(checkout / "envs" / "embed")
    monkeypatch.setattr(core, "make_env", lambda folder, base_py: (vpy, "existing"))
    monkeypatch.setattr(core, "ensure_torch", lambda *a: None)
    monkeypatch.setattr(core.base, "pip", lambda vpy, *args: None)
    found = {"torch": "2.10.0", "_cuda": "", "_gpu": "", "_mps_ok": mps_ok, "sentence_transformers": "5.7",
             "transformers": "5.22", "huggingface_hub": "1.33"}
    monkeypatch.setattr(core, "probe", lambda vpy, modules: {"ok": found, "bad": {}, "broken": {}})
    args = core.argparse.Namespace(check=False, reinstall=False)
    if mps_ok:
        core.ensure_env("memory", [], "mps", args)
        assert rows()["memory (embedder)"][0] == "OK" and "torch 2.10.0, Metal (mps) OK" in rows()["memory (embedder)"][1]
    else:
        with pytest.raises(core.SetupError, match="does not see the Apple GPU"):
            core.ensure_env("memory", [], "mps", args)


def test_a_first_run_on_apple_silicon_writes_metal_settings(checkout, monkeypatch):
    def make_env(key, base_py, device, args):
        folder = core.ENV_SPECS[key][0]
        make_envs(checkout, folder)
        core.row("OK ", core.ROW_NAMES[key], f"{folder} on {device}")
        return core.env_python(core.ENVS / folder)

    monkeypatch.setattr(core, "ensure_env", make_env)
    monkeypatch.setattr(core.base, "find_base_python", lambda explicit: (["python3.11"], (3, 11, 9)))
    monkeypatch.setattr(core, "gpu_info", lambda: None)
    apple_silicon(monkeypatch)
    monkeypatch.setattr(core, "ensure_speech_model", lambda args: core.row("OK ", "speech model", "verified"))
    monkeypatch.setattr(core, "ensure_hf_model", lambda label, vpy, folder, repo, *rest: core.row("OK ", label, repo))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = core.main(["--no-token-prompt"])
    got = rows()
    assert rc == 0, out.getvalue()
    assert got["GPU"][0] == "OK" and "Apple M1, 16 GB unified memory" in got["GPU"][1] and "mps" in got["GPU"][1]
    assert got["speech recognition"] == ("OK", "speech on mps") and got["vision (her eyes)"] == ("OK", "vision on mps")
    cfg = json.loads((checkout / "settings.json").read_text("utf-8"))
    assert (cfg["speech_device"], cfg["embedder"]["device"], cfg["embedder"]["dtype"]) == ("mlx", "mps", "fp16")
    assert cfg["vision"] == {**cfg["vision"], "enabled": True, "device": "mlx"}
    assert got["vision model"] == ("OK", "mlx-community/Qwen3-VL-2B-Instruct-4bit")       # the MLX build is fetched
    assert Path(cfg["speech_python"]).parts == ("envs", "speech", "bin", "python")


@pytest.mark.parametrize("key, folder, module", [("speech", "speech", "mlx_audio"), ("vision", "vision", "mlx_vlm")])
@pytest.mark.parametrize("device, native", [("mps", True), ("cuda", False), ("cpu", False)])
def test_her_ears_and_eyes_get_mlx_on_apple_silicon_only(checkout, monkeypatch, key, folder, module, device, native):
    make_envs(checkout, folder)
    vpy = core.env_python(checkout / "envs" / folder)
    monkeypatch.setattr(core, "make_env", lambda folder, base_py: (vpy, "created"))
    monkeypatch.setattr(core, "ensure_torch", lambda *a: None)
    pips, asked = [], []
    monkeypatch.setattr(core.base, "pip", lambda vpy, *args: pips.append(args))

    def probe(vpy, modules):
        asked.append(list(modules))
        return {"ok": {"torch": "2.10.0", "_cuda_ok": True, "_mps_ok": True, "_gpu": "GPU"}, "bad": {}, "broken": {}}

    monkeypatch.setattr(core, "probe", probe)
    core.ensure_env(key, [], device, core.argparse.Namespace(check=False, reinstall=False))
    files = [Path(a).relative_to(checkout).as_posix() for a in pips[0] if a.endswith(".txt")]
    assert files == [f"{folder}/requirements.txt"] + ([f"{folder}/requirements-mlx.txt"] if native else [])
    assert (module in asked[-1]) is native
    assert ("requirements-mlx.txt" in rows()[core.ROW_NAMES[key]][1]) is native


def test_her_memory_gets_no_mlx(checkout):
    """bge-m3 on MLX gave the same vectors as PyTorch but was slower on an M1: the embedder stays on mps."""
    assert "memory" not in core.NATIVE_EXTRAS and core.DEVICE_SETTINGS["mps"]["embedder"]["device"] == "mps"


def test_a_venv_python_that_links_to_its_base_python_is_still_named_inside_envs(checkout, tmp_path):
    """macOS and Linux venvs make bin/python a link to the Python they came from; settings.json must name the
    environment's own path, relative, not the base Python's or an absolute one."""
    base_python = tmp_path / "base" / "python3.11"
    base_python.parent.mkdir()
    base_python.write_bytes(b"")
    link = checkout / "envs" / "speech" / "bin" / "python"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(base_python)
    except OSError:
        pytest.skip("this system does not let the user make symbolic links")
    assert Path(core.rel(link)).parts == ("envs", "speech", "bin", "python")


def test_settings_point_at_the_new_environments(checkout):
    cfg = core.settings_from_example("cuda", vision_on=True)
    venv = ["Scripts", "python.exe"] if core.IS_WIN else ["bin", "python"]
    assert Path(cfg["brain_python"]).parts == ("envs", "brain", *venv)
    assert Path(cfg["embedder"]["python"]).parts == ("envs", "embed", *venv)
    assert cfg["vision"]["enabled"] is True and cfg["speech_device"] == "cuda:0"
    cpu = core.settings_from_example("cpu", vision_on=False)
    assert cpu["speech_device"] == "cpu" and cpu["embedder"]["device"] == "cpu" and cpu["embedder"]["dtype"] == "fp32"
    assert cpu["vision"]["enabled"] is False
    tts = cpu["services"]["tts"]                                              # her voice server block is kept
    assert Path(tts["command"][0]).parts == ("vendor", "tts-engine", ".venv", *venv) and tts["command"][1] == "main.py"
    assert Path(tts["cwd"]).parts == ("vendor", "tts-engine")


def test_the_voice_server_path_is_the_one_settings_example_json_has_on_windows(checkout):
    """On Windows the voice server's command and folder stay exactly as settings.example.json writes them; elsewhere
    they name the venv's bin/python and a / path, so the launcher finds it on Linux and macOS."""
    example = json.loads((checkout / "settings.example.json").read_text("utf-8-sig"))["services"]["tts"]
    tts = core.settings_from_example("cuda", vision_on=False)["services"]["tts"]
    if core.IS_WIN:
        assert tts["command"] == example["command"] and tts["cwd"] == example["cwd"]
    else:
        assert tts["command"][0] == "vendor/tts-engine/.venv/bin/python" and tts["cwd"] == "vendor/tts-engine"
        assert tts["command"][1:] == example["command"][1:]


def test_a_conda_environment_from_the_old_readme_is_used_as_it_is(checkout):
    if not core.IS_WIN:
        pytest.skip("conda -p layout is a Windows path")
    (checkout / "envs" / "brain").mkdir(parents=True)
    (checkout / "envs" / "brain" / "python.exe").write_bytes(b"")
    assert core.env_python(checkout / "envs" / "brain") == checkout / "envs" / "brain" / "python.exe"
    assert core.settings_from_example("cuda", False)["brain_python"] == str(Path("envs/brain/python.exe"))


def make_envs(checkout, *names):
    for name in names:
        exe = core.env_python(checkout / "envs" / name)
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"")


def test_settings_json_is_created_once_and_never_changed(checkout):
    args = core.argparse.Namespace(check=False)
    core.ensure_settings("cuda", True, args)
    path = checkout / "settings.json"
    assert json.loads(path.read_text("utf-8"))["vision"]["enabled"] is True
    assert rows()["settings.json"][0] == "OK" and "created" in rows()["settings.json"][1]
    core.ROWS.clear()
    core.ensure_settings("cuda", True, args)          # its environments are not made yet: their own rows say why
    mark, detail = rows()["settings.json"]
    assert mark == "--" and "not made yet" in detail and "see the speech recognition row" in detail
    make_envs(checkout, "brain", "speech", "embed", "vision")
    before = path.read_bytes()
    core.ROWS.clear()
    core.ensure_settings("cpu", True, args)                                   # other choices: the file stays as it is
    assert path.read_bytes() == before and rows()["settings.json"] == ("OK", "existing, not changed (its interpreters exist)")


def test_an_interpreter_outside_envs_that_is_gone_names_the_environment_to_use(checkout):
    cfg = core.settings_from_example("cuda", False)
    cfg["speech_python"] = str(checkout / "elsewhere" / "python.exe")
    (checkout / "settings.json").write_text(json.dumps(cfg), "utf-8")
    make_envs(checkout, "brain", "speech", "embed")
    with pytest.raises(core.SetupError) as caught:
        core.ensure_settings("cuda", False, core.argparse.Namespace(check=False))
    message = str(caught.value)
    assert "as speech_python, which does not exist" in message
    assert f"point speech_python at {core.rel(core.env_python(checkout / 'envs' / 'speech'))}" in message


def test_a_rerun_after_an_interrupted_first_run_ends_with_ok_settings(checkout, monkeypatch):
    """The first run made envs\\brain and settings.json, then stopped (Ctrl+C in the speech environment's torch
    download); the re-run makes the rest and its summary has no !! row for settings.json."""
    made = []

    def make_env(key, base_py, device, args):               # stands in for venv + torch + pip
        folder = core.ENV_SPECS[key][0]
        make_envs(checkout, folder)
        made.append(folder)
        exe = core.env_python(core.ENVS / folder)
        core.row("OK ", core.ROW_NAMES[key], f"{core.rel(exe)} (existing)")
        return exe

    monkeypatch.setattr(core, "ensure_env", make_env)
    monkeypatch.setattr(core.base, "find_base_python", lambda explicit: (["py", "-3.11"], (3, 11, 9)))
    monkeypatch.setattr(core, "gpu_info", lambda: ("NVIDIA GeForce RTX 5080", 16303))
    monkeypatch.setattr(core, "ensure_speech_model", lambda args: core.row("OK ", "speech model", "verified"))
    monkeypatch.setattr(core, "ensure_hf_model", lambda label, vpy, folder, repo, *rest: core.row("OK ", label, repo))
    make_envs(checkout, "brain")
    (checkout / "settings.json").write_text(json.dumps(core.settings_from_example("cuda", True)), "utf-8")
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = core.main([])
    got = rows()
    assert rc == 0, out.getvalue()
    assert made == ["brain", "speech", "embed", "vision"]
    assert got["settings.json"][0] == "OK" and not any(mark == "!!" for mark, _ in got.values())
    assert got["vision model"] == ("OK", "Qwen/Qwen3-VL-2B-Instruct")
    assert [n for n in got if n != "OpenAmika app"][-2:] == ["settings.json", "brain/.env"]   # after the environments
    start = ".\\Start_OpenAmika.bat" if core.IS_WIN else "./Start_OpenAmika.command" if core.IS_MAC else "launch.py"
    assert start in out.getvalue()                                         # PowerShell needs the .\


def test_models_named_in_settings_json_are_the_ones_fetched(checkout):
    assert core.chosen_models("cuda") == ("BAAI/bge-m3", "qwen3-vl-2b", "cuda")
    assert core.chosen_models("mps") == ("BAAI/bge-m3", "qwen3-vl-2b", "mlx")
    cfg = core.settings_from_example("cuda", True)
    cfg["embedder"]["model"], cfg["vision"]["model"] = "intfloat/multilingual-e5-large", "smolvlm2-500m"
    (checkout / "settings.json").write_text(json.dumps(cfg), "utf-8")
    assert core.chosen_models("mps") == ("intfloat/multilingual-e5-large", "smolvlm2-500m", "cuda")
    assert core.vision_repo("smolvlm2-500m") == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    # on mlx the MLX build; a model without one stays the PyTorch repository (the service runs it on mps)
    assert core.vision_repo("qwen3-vl-2b", "mlx") == "mlx-community/Qwen3-VL-2B-Instruct-4bit"
    assert core.vision_repo("qwen3-vl-2b", "cuda") == "Qwen/Qwen3-VL-2B-Instruct"
    assert core.vision_repo("smolvlm2-500m", "mlx") == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    with pytest.raises(core.SetupError, match="does not know"):
        core.vision_repo("no-such-model")


def test_a_damaged_package_is_installed_again_but_never_torch_or_a_too_long_path():
    found = {"bad": {"cv2": "ImportError: DLL load failed while importing cv2: The specified module could not be found.",
                     "torch": "OSError: [WinError 126] fbgemm.dll", "PIL": "ImportError: cannot import name '_imaging'",
                     "resampy": "ImportError: DLL load failed while importing _box: The filename or extension is too long."},
             "broken": {"cv2": ["opencv-python==4.12.0.88"], "torch": ["torch==2.10.0+cu128"], "PIL": ["pillow==12.0.0"],
                        "resampy": ["resampy==0.4.3"]}}
    assert core.damaged_dists(found) == ["opencv-python==4.12.0.88", "pillow==12.0.0"]
    assert core.damaged_dists({"bad": {"funasr": "ModuleNotFoundError"}, "broken": {}}) == []


def test_brain_env_file_is_copied_and_a_missing_key_is_informational(checkout):
    args = core.argparse.Namespace(check=False)
    core.ensure_env_file(args)
    assert (checkout / "brain" / ".env").read_text("utf-8") == (checkout / ".env.example").read_text("utf-8")
    mark, detail = rows()["brain/.env"]
    assert mark == "--" and "no OpenRouter key yet" in detail and "wizard" in detail
    (checkout / "brain" / ".env").write_text("OPENROUTER_API_KEY=placeholder-for-the-test-1234\n", "utf-8")
    core.ROWS.clear()
    core.ensure_env_file(args)
    assert rows()["brain/.env"] == ("OK", "OpenRouter key set (...1234)")


def test_onedrive_detection_uses_windows_own_variables(tmp_path, monkeypatch):
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(var, raising=False)
    named_like_it = tmp_path / "C--Users-x-OneDrive-Desktop" / "OpenAmika"
    named_like_it.mkdir(parents=True)
    assert core.synced_by_onedrive(named_like_it) is False                    # the word alone is not a sync
    monkeypatch.setenv("OneDrive", str(tmp_path / "C--Users-x-OneDrive-Desktop"))
    assert core.synced_by_onedrive(named_like_it) is True


def test_check_on_an_empty_checkout_lists_everything_and_changes_nothing(checkout, monkeypatch):
    monkeypatch.setattr(core, "gpu_info", lambda: ("NVIDIA GeForce RTX 5080", 16303))
    monkeypatch.setattr(core, "hf_cached", lambda repo: None)
    monkeypatch.setattr(core, "ensure_speech_model", lambda args: (_ for _ in ()).throw(
        core.SetupError("speech/models/ is not complete: run this script without --check")))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = core.main(["--check"])
    got = rows()
    assert rc == 1
    assert got["brain"][0] == "!!" and "not created yet" in got["brain"][1]
    assert got["settings.json"][0] == "!!" and got["speech model"][0] == "!!"
    assert got["memory model"][0] == "--" and "skipped: needs memory (embedder)" in got["memory model"][1]
    assert got["vision (her eyes)"] == ("--", "not installed yet: this script installs them on this GPU")
    assert "Not ready: run this script without --check" in out.getvalue()
    assert sorted(p.name for p in checkout.iterdir()) == [".env.example", "brain", "settings.example.json"]


# ---- OpenAmika.app on a Mac (her desktop pet window is its pet mode): built with the rest when Swift is there -------
@pytest.fixture()
def app_sources(checkout, monkeypatch):
    """A checkout with app-macos/ on a Mac; app-macos/build.py played: it makes the app and stamps its sources."""
    apple_silicon(monkeypatch)
    (checkout / "app-macos" / ".build").mkdir(parents=True)
    (checkout / "app-macos" / "main.swift").write_text("print(1)\n", "ascii")
    builds = []
    real_run = core.subprocess.run

    def run(cmd, *a, **kw):
        if any(str(part).endswith(str(Path("app-macos", "build.py"))) for part in cmd):
            builds.append(cmd)
            binary = checkout / "envs" / "app" / "OpenAmika.app" / "Contents" / "MacOS" / "OpenAmika"
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_text("app", "ascii")
            stamp = checkout / "envs" / "app" / "openamika-source.sha256"
            stamp.write_text(core.app_source_digest(checkout / "app-macos") + "\n", "ascii")
            return core.subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(core.subprocess, "run", run)
    return builds


def run_app_step(*argv):
    core.ROWS.clear()
    steps = core.base.Steps()
    steps.run("OpenAmika app", core.ensure_mac_app, core.argparse.Namespace(check="--check" in argv))
    return rows()["OpenAmika app"], steps.failed


def test_the_app_is_built_once_and_again_when_its_sources_change(checkout, app_sources, monkeypatch):
    monkeypatch.setattr(core, "swift_found", lambda: True)
    assert run_app_step("--check") == (("!!", "not built yet: run this script without --check to build it"),
                                       ["OpenAmika app"])
    assert app_sources == []                                               # --check builds nothing
    (mark, detail), failed = run_app_step()
    assert mark == "OK" and "built" in detail and len(app_sources) == 1 and failed == []
    assert run_app_step("--check")[0] == ("OK", f"{core.rel(checkout / 'envs' / 'app' / 'OpenAmika.app')} "
                                                "(built from this app-macos/)")
    run_app_step()
    assert len(app_sources) == 1                                           # in place: not built again
    (checkout / "app-macos" / "main.swift").write_text("print(2)\n", "ascii")   # an update changed the app
    (mark, detail), failed = run_app_step("--check")
    assert mark == "!!" and detail.startswith("app-macos/ changed since it was built") and failed == ["OpenAmika app"]
    run_app_step()
    assert len(app_sources) == 2 and run_app_step("--check")[0][0] == "OK"
    (checkout / "app-macos" / ".DS_Store").write_bytes(b"\0")             # Finder's files are no change
    (checkout / "app-macos" / ".build" / "debug.yaml").write_text("x", "ascii")   # nor are SwiftPM's (swift test)
    assert run_app_step("--check")[0][0] == "OK"


def test_without_swift_the_app_is_informational_and_check_still_passes(checkout, app_sources):
    (mark, detail), failed = run_app_step("--check")
    assert mark == "--" and "xcode-select --install" in detail and "browser" in detail and failed == []
    assert run_app_step()[0][0] == "--" and app_sources == []


def test_a_mac_setup_ends_with_the_voice_step_left_to_the_person(checkout, monkeypatch):
    monkeypatch.setattr(core, "ensure_env", lambda key, *a: (make_envs(checkout, core.ENV_SPECS[key][0]),
                                                             core.row("OK ", core.ROW_NAMES[key], "made"))[0])
    monkeypatch.setattr(core.base, "find_base_python", lambda explicit: (["python3.11"], (3, 11, 9)))
    monkeypatch.setattr(core, "gpu_info", lambda: None)
    apple_silicon(monkeypatch)
    monkeypatch.setattr(core, "ensure_speech_model", lambda args: core.row("OK ", "speech model", "verified"))
    monkeypatch.setattr(core, "ensure_hf_model", lambda label, *rest: core.row("OK ", label, "cached"))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert core.main(["--no-token-prompt"]) == 0
    text = out.getvalue()
    assert rows()["OpenAmika app"][0] == "--"                             # the fixture's Mac has no Swift
    assert "One step is left, and only you can do it" in text and "accept yourself (type yes)" in text
    voice = core.rel(core.env_python(checkout / "envs" / "brain")) + " " + str(Path("scripts", "setup_tts.py"))
    assert f"1. {voice}" in text and "2. ./Start_OpenAmika.command" in text
    (checkout / "vendor" / "tts-engine").mkdir(parents=True)
    (checkout / "vendor" / "tts-engine" / "install.json").write_text("{}", "ascii")   # her voice is in place
    with contextlib.redirect_stdout(io.StringIO()) as out:
        core.main(["--no-token-prompt"])
    assert "One step is left" not in out.getvalue() and "Done. Next:" in out.getvalue()


def test_the_windows_entry_point_parses_and_needs_no_bom():
    ps1 = ROOT / "scripts" / "setup_windows.ps1"
    raw = ps1.read_bytes()
    assert raw.isascii(), "non-ASCII text in a .ps1 needs a UTF-8 BOM for Windows PowerShell 5.1"
    assert b"setup_core.py" in raw and b"@args" in raw
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if not exe:
        pytest.skip("no PowerShell here")
    script = ("$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile($env:OA_PS1, [ref]$null, [ref]$e); "
              "if ($e.Count) { $e | ForEach-Object { $_.Message }; exit 1 }")
    import os
    import subprocess
    p = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True, text=True,
                       env={**os.environ, "OA_PS1": str(ps1)}, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr


def test_the_windows_entry_point_takes_3_11_then_3_12_and_passes_the_callers_folder_on():
    text = (ROOT / "scripts" / "setup_windows.ps1").read_text("ascii")
    assert "foreach ($want in @('3.11', '3.12'))" in text
    assert "$env:OPENAMIKA_CALLER_DIR = $callerDir" in text and "$env:OPENAMIKA_CALLER_SHELL" in text
    assert text.index("$callerDir = (Get-Location)") < text.index("Set-Location -LiteralPath $root")
    assert "numpy 1.26.4" in text


def fake_python(folder: Path, name: str, version: str, machine: str) -> None:
    """An executable `name` that answers setup_macos.sh's version question and otherwise says how it was run."""
    exe = folder / name
    exe.write_text("#!/bin/sh\n"
                   f'if [ "$1" = "-c" ]; then echo "{version} {machine}"; exit 0; fi\n'
                   f'echo "RAN {name} $*"\n', encoding="ascii")
    exe.chmod(0o755)


def run_macos_entry_point(bin_dir: Path, *args: str):
    import subprocess
    return subprocess.run(["/bin/sh", str(ROOT / "scripts" / "setup_macos.sh"), *args], capture_output=True, text=True,
                          cwd=str(bin_dir), timeout=60,
                          env={"PATH": f"{bin_dir}:/usr/bin:/bin:/usr/sbin", "HOME": str(bin_dir), "SHELL": "/bin/zsh"})


def test_the_macos_entry_point_parses_and_hands_every_option_on():
    text = (ROOT / "scripts" / "setup_macos.sh").read_text("ascii")
    assert "for want in 3.11 3.12" in text and "numpy 1.26.4" in text
    assert text.index("caller_dir=$(pwd)") < text.index('cd "$root"')
    assert 'export OPENAMIKA_CALLER_DIR="$caller_dir"' in text
    assert 'scripts/setup_core.py" "$@"' in text
    import subprocess
    assert subprocess.run(["sh", "-n", str(ROOT / "scripts" / "setup_macos.sh")]).returncode == 0


@pytest.mark.skipif(sys.platform != "darwin", reason="setup_macos.sh asks this Mac's sysctl for its architecture")
def test_the_macos_entry_point_takes_a_native_3_11_then_3_12(tmp_path):
    import platform
    native = "arm64" if platform.processor() == "arm" or platform.machine() == "arm64" else platform.machine()
    fake_python(tmp_path, "python3.11", "3.11", "x86_64" if native == "arm64" else "arm64")   # the wrong architecture
    fake_python(tmp_path, "python3.12", "3.12", native)
    p = run_macos_entry_point(tmp_path, "--check", "--vision", "off")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "RAN python3.12 -X utf8 " in p.stdout and p.stdout.rstrip().endswith("setup_core.py --check --vision off")
    fake_python(tmp_path, "python3.11", "3.11", native)
    p = run_macos_entry_point(tmp_path)
    assert "RAN python3.11 -X utf8 " in p.stdout


# ---- the window it runs in: the ZIP's nested folder, another folder, another shell ---------------------------------
def test_the_inner_folder_of_a_github_zip_is_recognised():
    for name in ("OpenAmika-main", "OpenAmika-1.0.0", "openamika-MAIN", "OpenAmika-v1.2"):
        inner = Path("C:/Users/me/Downloads") / name / name
        assert core.zip_outer(inner) == inner.parent, name
    assert core.zip_outer(Path("C:/OpenAmika")) is None
    assert core.zip_outer(Path("C:/Users/me/Downloads/OpenAmika-main")) is None          # unpacked "here": one level
    assert core.zip_outer(Path("D:/OpenAmika/OpenAmika")) is None                        # a clone inside a clone's name


def test_the_cd_line_suits_the_shell():
    root = Path("D:/Tools/OpenAmika")
    assert core.cd_command(root, "powershell") == f'cd "{root}"'
    assert core.cd_command(root, "cmd") == f'cd /d "{root}"'                             # cmd changes the drive with /d
    assert core.cd_command(root, "bash") == 'cd "/d/Tools/OpenAmika"'


def test_caller_shell_comes_from_the_windows_entry_point_or_git_bash(monkeypatch):
    for var in ("OPENAMIKA_CALLER_SHELL", "MSYSTEM"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(core, "IS_WIN", True)
    assert core.caller_shell() == "powershell"
    monkeypatch.setenv("OPENAMIKA_CALLER_SHELL", "cmd.exe")
    assert core.caller_shell() == "cmd"
    monkeypatch.setenv("OPENAMIKA_CALLER_SHELL", "powershell.exe")
    monkeypatch.setenv("MSYSTEM", "MINGW64")
    assert core.caller_shell() == "bash"


def test_a_mac_or_linux_terminal_gets_a_plain_cd_line_and_no_git_bash_note(monkeypatch, tmp_path):
    """setup_macos.sh passes $SHELL (zsh, bash): on macOS that is no Git Bash, and its cd line needs no drive letter."""
    monkeypatch.setattr(core, "IS_WIN", False)
    monkeypatch.setenv("OPENAMIKA_CALLER_SHELL", "bash")
    assert core.caller_shell() == "posix"
    clone, elsewhere = tmp_path / "OpenAmika", tmp_path / "elsewhere"
    clone.mkdir()
    elsewhere.mkdir()
    notes, cd = core.folder_notes(clone, elsewhere, core.caller_shell())
    assert cd == f'cd "{clone}"' and len(notes) == 1 and "Git Bash" not in notes[0]


def test_a_window_outside_her_folder_gets_the_exact_cd_line(tmp_path):
    outer = tmp_path / "OpenAmika-main"
    inner = outer / "OpenAmika-main"
    inner.mkdir(parents=True)
    notes, cd = core.folder_notes(inner, inner, "powershell")
    assert cd == f'cd "{inner}"' and notes == []                  # in the inner folder: fine, cd shown as a reminder
    notes, cd = core.folder_notes(inner, outer, "powershell")
    assert cd == f'cd "{inner}"' and "outer folder of the ZIP" in notes[0] and cd in notes[0]
    system32 = tmp_path / "Windows" / "System32"
    system32.mkdir(parents=True)
    notes, cd = core.folder_notes(inner, system32, "cmd")
    assert cd == f'cd /d "{inner}"' and str(system32) in notes[0]
    clone = tmp_path / "OpenAmika"
    clone.mkdir()
    assert core.folder_notes(clone, clone, "powershell") == ([], "")
    notes, _ = core.folder_notes(clone, clone, "bash")
    assert any("Git Bash" in n for n in notes)


def test_the_summary_ends_with_the_cd_line_when_the_window_is_elsewhere(checkout, monkeypatch, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("OPENAMIKA_CALLER_DIR", str(elsewhere))
    monkeypatch.delenv("MSYSTEM", raising=False)
    monkeypatch.setenv("OPENAMIKA_CALLER_SHELL", "powershell.exe")
    monkeypatch.setattr(core, "gpu_info", lambda: None)
    monkeypatch.setattr(core, "hf_cached", lambda repo: None)
    monkeypatch.setattr(core, "ensure_speech_model", lambda args: None)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        core.main(["--check"])
    text = out.getvalue()
    assert f'cd "{checkout}"' in text and str(elsewhere) in text


# ---- the Hugging Face token ---------------------------------------------------------------------------------------
@pytest.fixture()
def no_token(tmp_path, monkeypatch):
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        monkeypatch.setenv(var, "-")        # recorded first, so the HF_TOKEN the code sets is removed afterwards
        monkeypatch.delenv(var)
    saved = tmp_path / "hf" / "token"
    monkeypatch.setenv("HF_TOKEN_PATH", str(saved))
    return saved


def ns(**kw):
    import argparse
    return argparse.Namespace(**{"check": False, "no_token_prompt": False, **kw})


def test_a_token_already_set_is_used_without_asking(no_token, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "x" * 30)
    mark, note = core.ask_hf_token(ns(), ask=lambda prompt: pytest.fail("asked"))
    assert mark.strip() == "OK" and "HF_TOKEN" in note and "x" * 30 not in note


def test_no_console_or_check_never_asks(no_token, monkeypatch):
    monkeypatch.setattr(core, "console_input", lambda: False)
    mark, note = core.ask_hf_token(ns(), ask=lambda prompt: pytest.fail("asked"))
    assert mark.strip() == "--" and "huggingface.co/settings/tokens" in note
    monkeypatch.setattr(core, "console_input", lambda: True)
    assert core.ask_hf_token(ns(check=True), ask=lambda prompt: pytest.fail("asked"))[0].strip() == "--"
    assert core.ask_hf_token(ns(no_token_prompt=True), ask=lambda prompt: pytest.fail("asked"))[0].strip() == "--"


def test_a_pasted_token_is_checked_set_and_saved_like_hf_auth_login(no_token, monkeypatch):
    monkeypatch.setattr(core, "console_input", lambda: True)
    token = "hf_" + "AbCd" * 8 + "wxyz"
    with contextlib.redirect_stdout(io.StringIO()) as out:
        mark, note = core.ask_hf_token(ns(), ask=lambda prompt: f"  {token} \n", check=lambda t: t == token)
    assert mark.strip() == "OK" and "...wxyz" in note and token not in note and token not in out.getvalue()
    assert "huggingface.co/settings/tokens" in out.getvalue()
    assert core.os.environ["HF_TOKEN"] == token
    assert no_token.read_text("utf-8") == token
    assert core.base.hf_token(None)[0] == token                      # setup_tts.py finds it from now on
    del core.os.environ["HF_TOKEN"]
    assert core.base.hf_token(None) == (token, "`hf auth login`")    # also in a new window (the saved file)


def test_enter_skips_and_a_wrong_token_is_not_kept(no_token, monkeypatch):
    monkeypatch.setattr(core, "console_input", lambda: True)
    with contextlib.redirect_stdout(io.StringIO()):
        assert core.ask_hf_token(ns(), ask=lambda prompt: "")[0].strip() == "--"
        mark, note = core.ask_hf_token(ns(), ask=lambda prompt: "hf_" + "z" * 30, check=lambda t: False)
        assert mark.strip() == "--" and "did not accept" in note
        mark, note = core.ask_hf_token(ns(), ask=lambda prompt: "my password", check=lambda t: True)
        assert mark.strip() == "--" and "start with hf_" in note
    assert not no_token.exists() and "HF_TOKEN" not in core.os.environ


# ---- Python 3.11 / 3.12 / 3.13 ------------------------------------------------------------------------------------
def test_python_3_11_and_3_12_are_allowed_3_13_is_not():
    ok = core.base.ok_version
    assert ok((3, 11, 9)) and ok((3, 12, 7))
    assert not ok((3, 10, 14)) and not ok((3, 13, 1)) and not ok((3, 14, 0)) and not ok(None)
    assert "numpy 1.26.4" in core.PYTHON_NEEDED and "3.13" in core.PYTHON_NEEDED


def test_the_base_python_prefers_3_11_then_takes_3_12_and_refuses_3_13(monkeypatch):
    base = core.base
    monkeypatch.setattr(base.shutil, "which", lambda name: None)
    def versions(table):
        monkeypatch.setattr(base, "py_version", lambda cmd: table.get(" ".join(cmd[1:]) if cmd[0] == "py" else "self"))
    versions({"self": (3, 12, 7), "-3.11": (3, 11, 9), "-3.12": (3, 12, 7)})
    assert base.find_base_python(None) == (["py", "-3.11"], (3, 11, 9)) if base.IS_WIN else True
    versions({"self": (3, 12, 7)})
    with contextlib.redirect_stdout(io.StringIO()) as out:
        cmd, v = base.find_base_python(None)
    assert v == (3, 12, 7) and "only 3.11 is tested" in out.getvalue()
    versions({"self": (3, 13, 1)})
    with pytest.raises(core.SetupError, match="numpy"):
        base.find_base_python(None)


def test_check_says_when_an_update_changed_a_requirements_file(checkout):
    import argparse
    py = core.env_python(core.ENVS / "brain")
    py.parent.mkdir(parents=True)
    py.write_bytes(b"")
    (core.ENVS / "brain" / "openamika-requirements.sha256").write_text("an older requirements file", "utf-8")
    (checkout / "brain" / "requirements.txt").write_text("flask==3.0.0\n", "utf-8")
    with pytest.raises(core.SetupError, match="changed since it was installed"):
        core.ensure_env("brain", [], "cpu", argparse.Namespace(check=True, reinstall=False))


# ---- the Hugging Face models: their weights fetched here, resumable ----------------------------------------------
def test_the_weight_files_are_the_ones_a_loader_reads():
    def f(name, size=10):
        return {"rfilename": name, "size": size, "lfs": {"sha256": "ab" * 32, "size": size}}
    bin_only = [f("pytorch_model.bin"), f("onnx/model.onnx_data"), {"rfilename": "config.json", "size": 5}]
    assert [w[0] for w in core.weight_files(bin_only)] == ["pytorch_model.bin"]
    both = [f("model.safetensors"), f("pytorch_model.bin"), f("tokenizer.json")]
    assert [w[0] for w in core.weight_files(both)] == ["model.safetensors"]
    sharded = [f("model-00001-of-00002.safetensors"), f("model-00002-of-00002.safetensors")]
    assert len(core.weight_files(sharded)) == 2
    assert core.weight_files([f("onnx/model.onnx")]) == []


def test_an_interrupted_weight_download_continues_where_it_stopped(tmp_path, monkeypatch):
    import hashlib
    import http.server
    import threading
    import urllib.parse
    data = bytes(range(256)) * 4096                      # 1 MB of weights
    sha = hashlib.sha256(data).hexdigest()
    commit = "c0ffee" * 6 + "abcd"
    ranges = []

    class Hub(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            path = urllib.parse.urlsplit(self.path).path
            if path == "/api/models/org/model/revision/main":
                body = json.dumps({"sha": commit, "siblings": [
                    {"rfilename": "config.json", "size": 2},
                    {"rfilename": "model.safetensors", "size": len(data), "lfs": {"sha256": sha, "size": len(data)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            assert path == f"/org/model/resolve/{commit}/model.safetensors", path
            start = 0
            if self.headers.get("Range"):
                start = int(self.headers["Range"].split("=")[1].split("-")[0])
                ranges.append(start)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:])

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(core.base, "HF", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    target = tmp_path / "hub" / "models--org--model" / "snapshots" / commit / "model.safetensors"
    target.parent.mkdir(parents=True)
    (target.parent / "model.safetensors.part").write_bytes(data[:300_000])      # an earlier run stopped here
    env = tmp_path / "envs" / "vision"
    env.mkdir(parents=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            note = core.prefetch_weights("org/model", env)
            again = core.prefetch_weights("org/model", env)
    finally:
        server.shutdown()
    assert target.read_bytes() == data and ranges == [300_000]
    assert "continuing at" in out.getvalue()
    assert "downloaded and checked" in note and "in place and checked" in again and ranges == [300_000]


def test_progress_lines_show_speed_and_what_is_left():
    line = core.base.progress_line("model.safetensors", 1_000_000_000, 4_000_000_000, 10e6)
    assert "1,000 / 4,000 MB (25%)" in line and "10.0 MB/s" in line and "3.0 GB left" in line and "about 5 min" in line
    assert "50 KB/s" in core.base.progress_line("x", 1, 10_000_000, 50e3)
    assert core.base.progress_line("x", 5_000_000, 0, 2e6) == "x: 5 MB so far, 2.0 MB/s"
