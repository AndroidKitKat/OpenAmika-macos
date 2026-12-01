"""vendor/tts-engine/main.py: which torch device and precision her voice server runs on (CUDA on Windows and Linux,
Apple's MPS on Apple Silicon, else the CPU) and what it asks of upstream there. Offline: main.py imports only the
standard library at module level, so no torch is needed here."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("tts_engine_main", ROOT / "vendor" / "tts-engine" / "main.py")
engine = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = engine            # its dataclasses look their module up while it loads
_spec.loader.exec_module(engine)


def test_auto_takes_cuda_then_mps_then_cpu():
    assert engine.resolve_device("auto", True, False, None) == ("cuda", True, [])      # NVIDIA: fp16 by default
    assert engine.resolve_device("auto", False, True, None) == ("mps", False, [])     # Apple Silicon: fp32
    assert engine.resolve_device("auto", False, False, None) == ("cpu", False, [])


def test_a_windows_machine_keeps_what_it_had():
    """cuda:N with CUDA, fp16 by default, --no-half honoured; CUDA asked for without CUDA (and no MPS on Windows)
    falls back to the CPU in fp32, with the reason in the log."""
    assert engine.resolve_device("cuda:1", True, False, None) == ("cuda:1", True, [])
    assert engine.resolve_device("cuda", True, False, False) == ("cuda", False, [])
    dev, fp16, warnings = engine.resolve_device("cuda", False, False, None)
    assert (dev, fp16) == ("cpu", False) and warnings == ["cuda requested but not available; using cpu"]


def test_a_device_that_is_not_there_falls_back_along_the_auto_order():
    assert engine.resolve_device("cuda", False, True, None)[0] == "mps"               # a Mac told to use CUDA
    assert engine.resolve_device("mps", False, False, None)[:2] == ("cpu", False)     # MPS asked for, none there
    assert engine.resolve_device("cpu", True, True, None) == ("cpu", False, [])       # cpu is always honoured


@pytest.mark.parametrize("device", ["mps", "cpu"])
def test_fp16_is_refused_off_cuda_with_a_warning(device):
    """On MPS upstream's v2Pro speaker-verification features fail in fp16 (kaldi fbank: Unsupported dtype Half)."""
    dev, fp16, warnings = engine.resolve_device(device, False, True, True)
    assert (dev, fp16) == (device, False) and warnings == [f"fp16 is not supported on {device}; using fp32"]


def test_the_cuda_graph_loop_is_asked_for_on_cuda_only():
    assert engine.accel_options("cuda", False) == {"use_cuda_graph": True, "use_flash_attention": True}
    assert engine.accel_options("cuda:0", True) == {"use_cuda_graph": False, "use_flash_attention": True}
    for dev in ("mps", "cpu"):
        assert engine.accel_options(dev, False) == {"use_cuda_graph": False, "use_flash_attention": False}


def test_the_device_option_is_checked_when_the_server_starts(capsys):
    assert engine.parse_args(["--device", "MPS"]).device == "mps"
    assert engine.parse_args(["--device", "cuda:1"]).device == "cuda:1"
    with pytest.raises(SystemExit):
        engine.parse_args(["--device", "gpu"])
    assert "--device must be auto, cuda, cuda:N, mps or cpu" in capsys.readouterr().err


@pytest.mark.parametrize("option,native", [("gpt_runtime", "mlx"), ("sovits_runtime", "coreml")])
def test_apple_native_runtimes_run_only_on_apple_gpus_unless_asked(option, native):
    assert engine.runtime_for("auto", "mps", native) == native
    for dev in ("cuda", "cuda:1", "cpu"):
        assert engine.runtime_for("auto", dev, native) == "torch"     # Windows and Linux keep upstream's code
    assert engine.runtime_for("torch", "mps", native) == "torch" and engine.runtime_for(native, "cpu", native) == native
    assert getattr(engine.parse_args([]), option) == "auto"
    assert getattr(engine.parse_args([f"--{option.replace('_', '-')}", native]), option) == native
    with pytest.raises(SystemExit):
        engine.parse_args([f"--{option.replace('_', '-')}", "metal"])


def test_torch_runs_on_the_cpu_where_apple_runtimes_carry_the_heavy_stages():
    """On an Apple GPU with the GPT loop on MLX and the generator on Core ML, upstream's torch modules go to the CPU
    (PyTorch's MPS backend keeps memory for every new input shape); a stage left on torch keeps them on MPS."""
    assert engine.torch_device_for("mps", "auto", "auto") == "cpu"
    assert engine.torch_device_for("mps", "mlx", "coreml") == "cpu"
    assert engine.torch_device_for("mps", "torch", "auto") == "mps"
    assert engine.torch_device_for("mps", "auto", "torch") == "mps"
    for dev in ("cuda", "cuda:1", "cpu"):                     # Windows, Linux and plain CPUs keep what they had
        assert engine.torch_device_for(dev, "auto", "auto") == dev


def test_the_health_report_carries_the_process_footprint():
    mb = engine.process_footprint_mb()
    if sys.platform == "darwin" or sys.platform.startswith("linux"):
        assert isinstance(mb, int) and 1 < mb < 1 << 20
    else:
        assert mb is None


def test_a_reference_clips_speaker_embedding_is_computed_once():
    """Upstream computes the v2Pro speaker embedding from the same reference clip in every request; the memo computes
    it once per clip (a clip is one audio tensor in the reference's prompt cache) and again for another clip."""
    class Clip:                               # stands in for a torch tensor: it takes attributes
        pass

    class SV:
        def __init__(self):
            self.calls = 0

        def compute_embedding3(self, wav):
            self.calls += 1
            return ("emb", id(wav))

    sv = SV()
    assert engine.install_sv_memo(sv) == "once per reference clip"
    assert engine.install_sv_memo(sv) == "once per reference clip"           # a speaker switch: not wrapped twice
    a, b = Clip(), Clip()
    assert sv.compute_embedding3(a) == sv.compute_embedding3(a) == ("emb", id(a))
    assert sv.compute_embedding3(b) == ("emb", id(b)) and sv.calls == 2
    assert engine.install_sv_memo(None) == "none"                            # v2 voices have no speaker embedding


@pytest.mark.parametrize("package", ["mlx", "coremltools"])
def test_apple_runtimes_are_installed_on_apple_silicon_only(package):
    from packaging.requirements import Requirement
    lines = (ROOT / "vendor" / "tts-engine" / "requirements-tts.txt").read_text(encoding="utf-8").splitlines()
    req = Requirement(next(ln for ln in lines if ln.startswith(package + "==")).split("#")[0].strip())
    machines = {("win32", "AMD64"): False, ("linux", "x86_64"): False, ("linux", "aarch64"): False,
                ("darwin", "x86_64"): False, ("darwin", "arm64"): True}
    for (plat, machine), wanted in machines.items():
        assert req.marker.evaluate({"sys_platform": plat, "platform_machine": machine}) is wanted, (plat, machine)
